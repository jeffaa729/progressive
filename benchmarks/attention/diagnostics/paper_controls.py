"""One-query algorithm controls for the 32K screen, reported separately from CUDA timings.

LoD reuses the upstream PyTorch cache and decode implementation. Multipole
uses the upstream clustering routine with an eager reference for the SM89
decode. CompKV and Tilt are equation-level adaptations to 32-token pages.
All masks here materialize dense intermediates for quality measurement.
"""

import ast
import json
import math
import subprocess
import sys
from importlib import import_module
from statistics import NormalDist
from types import ModuleType

import torch
import torch.nn.functional as F

from benchmarks.attention.config import CAPTURE, DATA, LAB
from benchmarks.attention.metrics import attention_fp32, load_capture, quality
from kernels.attention.sparse.fier import FIER

UP = DATA / "upstream"
PINS = {
    "FIER": "e0b34153591dd7a55171f09f30abee35b0f08356",
    "LoD-paper": "8a47a3117d659138d0f8b20f1170ccb4b0b6db00",
    "MultipoleAttention": "db65e51d582b9bcb89807b9d9397c3532d1099ef",
}
BUDGETS = (512, 1024, 2048, 4096, 8192)


def source(name):
    path = UP / name
    actual = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != PINS[name]:
        raise ValueError(f"{name} requires {PINS[name]}")
    return path


def fier_reference(q, k, v):
    """Run the pinned evaluation helpers directly, independent of the model wrappers."""
    path = source("FIER") / "evaluation" / "fier_attention.py"
    names = {
        "process_input_by_channel",
        "quantize_by_channel_and_pack_cache",
        "dequantize_by_channel_and_unpack_cache",
        "puesudo_quantization_by_channel",
        "top_budget_mask",
    }
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    scope = {"torch": torch, "F": F}
    exec(compile(tree, str(path), "exec"), scope)
    keys, values = [x.transpose(1, 2) for x in (k, v)]
    query = q.transpose(1, 2)
    approx = scope["puesudo_quantization_by_channel"](keys.contiguous(), 32, 1)
    score = (query @ approx.repeat_interleave(2, dim=1).mT) / math.sqrt(128)
    assert score.isfinite().all()
    full = query @ keys.repeat_interleave(2, dim=1).mT / math.sqrt(128)
    op = FIER(q, k, v)
    records = []
    for n in (512, 1024, 4096, 8192, 16384):
        chosen = scope["top_budget_mask"](score, n)
        p = full.masked_fill(~chosen, -torch.inf).float().softmax(-1)
        reference = (p @ values.repeat_interleave(2, dim=1).float()).transpose(1, 2)
        own = op(n)
        own_ids = op.scores().topk(n, sorted=False).indices
        overlap = chosen.squeeze(2).gather(2, own_ids).float().mean().item()
        records.append(
            dict(
                budget=n,
                overlap=overlap,
                variant_gap=quality(own, reference),
                reference_error=quality(reference, attention_fp32(q, k, v)),
            )
        )
        print(
            "FIER",
            n,
            round(overlap, 4),
            round(records[-1]["variant_gap"]["relative_l2_pct"], 3),
        )
    return records


def lod(q, k, v):
    # Load the standalone engine with its sibling config, bypassing optional HF integration.
    name = "_lod_reference"
    engine = ModuleType(name)
    engine.__path__ = [str(source("LoD-paper") / "language-lod" / "lod_attention")]
    sys.modules[name] = engine
    mod = import_module(name + ".pytorch_engine")
    key, value = k.transpose(1, 2), v.transpose(1, 2)
    length = k.size(1) - 1
    for mode in ("two-tier", "three-tier-bf16"):
        op = mod.PytorchLODAttention(mode=mode)
        cache = op._new_cache(
            key[:, :, :length],
            value[:, :, :length],
            torch.zeros(1, device=k.device, dtype=torch.long),
            length,
        )
        cfg = op.config
        for start in range(cfg.prefill_block_size, length, cfg.prefill_block_size):
            cache = op._compress_to(
                cache,
                op._archive_target(max(0, start - cfg.prefill_lookback)),
                context_length=start,
            )
        cache = op._compress_to(cache, op._decode_target(length), context_length=length)
        result, _ = op._decode_one(
            q.transpose(1, 2),
            key[:, :, length:],
            value[:, :, length:],
            cache,
            scale=128**-0.5,
        )
        yield "LoD upstream FP16", mode, None, result.transpose(1, 2)


def multipole(q, k, v):
    sys.path.insert(0, str(source("MultipoleAttention")))
    km = import_module("multipoleattention.kmeans_ops_sequential")
    keys, vals = [x[0].transpose(0, 1).contiguous() for x in (k, v)]
    query = q.reshape(8, 2, 128).float() * 128**-0.5
    with torch.random.fork_rng(devices=[0]), torch.compiler.set_stance("force_eager"):
        torch.manual_seed(42)
        blocks = [km.block_kmeans(block, 256) for block in keys.split(8192, dim=1)]
    centers = torch.cat([block[0] for block in blocks], 1).float()
    ids = torch.cat([block[2] + i * 256 for i, block in enumerate(blocks)], 1)
    # Recount after the last Lloyd reassignment so each token has unit total mass.
    counts = centers.new_zeros(8, 1024).scatter_add_(
        1, ids, torch.ones_like(ids, dtype=torch.float32)
    )
    logits = query @ centers.mT
    weights = (logits - logits.amax(-1, True)).exp()
    score = (weights / (weights * counts[:, None]).sum(-1, True)).mean(1)
    order = score.argsort(-1, descending=True)
    total = counts.gather(1, order).cumsum(-1)
    exact = query @ keys.float().mT
    coarse = logits.gather(2, ids[:, None].expand(-1, 2, -1))
    for budget in BUDGETS:
        cut = score.gather(1, order.gather(1, (total > budget).int().argmax(-1, True)))
        chosen = (score > cut).gather(1, ids)
        scores = torch.where(chosen[:, None], exact, coarse)
        out = scores.softmax(-1) @ vals.float()
        yield (
            "Multipole 1-level adapted",
            budget,
            chosen.float().sum(-1).mean().item(),
            out.reshape_as(q),
        )


def vattention(q, k, v):
    """Algorithms 1-2, denominator relaxation, oracle top-k as in vattention_oracle.py.

    Sample uniformly from the complement without replacement and use a
    separate pilot. Count both passes in the logical number of token visits.
    """
    length = k.size(1)
    queries = q.reshape(8, 2, 128).float() * 128**-0.5
    scores = queries @ k[0].transpose(0, 1).float().mT
    values = v[0].transpose(0, 1).float()
    w = (scores - scores.amax(-1, True)).exp()
    window = 128
    heavy = 1024
    hot = scores[..., window:-window].topk(heavy).indices + window
    fixed = torch.zeros_like(w, dtype=torch.bool).scatter_(-1, hot, True)
    fixed[..., :window] = True
    fixed[..., -window:] = True
    ns = length - heavy - 2 * window
    pilot = int(0.01 * ns)
    ppf = NormalDist().inv_cdf(0.95)
    for seed in range(42, 47):
        rng = torch.Generator(device=q.device).manual_seed(seed)

        def permutation():
            return (
                torch.rand(w.shape, device=q.device, generator=rng)
                .masked_fill(fixed, 2.0)
                .argsort(-1)
            )

        sample = w.gather(-1, permutation()[..., :pilot])
        z = (w * fixed).sum(-1) + ns * sample.mean(-1)
        draw_order = permutation().argsort(-1)
        for epsilon in [0.05, 0.10, 0.15]:
            budget = (
                ((ppf * ns * sample.std(-1) / (epsilon * z)) ** 2)
                .ceil()
                .clamp(pilot, ns)
            )
            weight = w * (
                fixed.float()
                + (draw_order < budget[..., None]) * (ns / budget[..., None])
            )
            out = (weight / weight.sum(-1, True)) @ values
            visits = float(budget.mean()) + pilot + length - ns
            yield (
                "vAttention oracle adapted",
                [epsilon, seed],
                visits,
                out.reshape_as(q),
            )


def pages(q, k, v):
    query = q.view(8, 2, 128).float() * 128**-0.5
    keys, values = [
        x[0].transpose(0, 1).reshape(8, 1024, 32, 128).float() for x in (k, v)
    ]

    def dot(keys):
        return query @ keys.mT

    true = (query @ keys.flatten(1, 2).mT).view(8, 2, 1024, 32)

    def refine(tag, score, coarse, mean_v, extra=None):
        for budget in BUDGETS + (32768,):
            chosen = score.topk(budget // 32).indices
            mask = torch.zeros_like(score, dtype=torch.bool).scatter_(1, chosen, True)
            z = true.masked_fill(~mask[:, None, :, None], -torch.inf).flatten(2)
            terms = [z, coarse.masked_fill(mask[:, None], -torch.inf)]
            vals = [
                values.flatten(1, 2)[:, None].expand(-1, 2, -1, -1),
                mean_v.expand(-1, 2, -1, -1),
            ]
            if extra is not None:
                ls, val = extra
                terms.append(ls.masked_fill(mask[:, None], -torch.inf))
                vals.append(val[:, None].expand(-1, 2, -1, -1))
            p = torch.cat(terms, -1).softmax(-1)
            out = sum(
                (w.unsqueeze(2) @ x).squeeze(2)
                for w, x in zip(p.split([x.size(2) for x in vals], -1), vals)
            )
            yield tag, budget, budget, out.reshape_as(q)

    # CompKV equations 8-10. Eight groups of 16 channels, plain mean compensation.
    mk = keys.mean(2)
    mv = values.mean(2)
    var = keys.var(2, correction=0).view(8, 1024, 8, 16).mean(-1)
    variance = query.square().view(8, 2, 8, 16).sum(-1) @ var.mT
    mass = dot(mk) + math.log(32)
    score = ((mass + 0.5 * variance).softmax(-1) * variance).sum(1)
    yield from refine("CompKV eq.8-10", score, mass, mv[:, None])

    # Tilt eq.3-7, rank one, with a farthest outlier and sink + last two pages.
    ix = (keys - mk[:, :, None]).square().sum(-1).argmax(-1)
    mask = ix[..., None] == torch.arange(32, device=k.device)
    kp, vp = [
        x.gather(2, ix[..., None, None].expand(-1, -1, 1, 128)).squeeze(2)
        for x in (keys, values)
    ]
    mk, mv = [(32 * x - y) / 31 for x, y in [(mk, kp), (mv, vp)]]
    x = (keys - mk[:, :, None]).masked_fill(mask[..., None], 0)
    z = (values - mv[:, :, None]).masked_fill(mask[..., None], 0)
    # Leading principal direction via power iteration, initialized by the largest centered key.
    u = x.gather(
        2, x.norm(dim=-1).argmax(-1)[..., None, None].expand(-1, -1, 1, 128)
    ).mT
    for _ in range(12):
        u = torch.nn.functional.normalize(x.mT @ (x @ u), dim=-2)
    proj = x @ u
    lam = proj.square().sum(-2).squeeze(-1) / 31
    gamma = (z.mT @ proj).squeeze(-1) / 31
    a = dot(u.squeeze(-1))
    rv = z.norm(dim=-1).amax(-1)[:, None]
    delta = query.norm(dim=-1, keepdim=True) * x.norm(dim=-1).amax(-1)[:, None]
    loglo = math.log(31) + dot(mk)
    ell = loglo + torch.minimum(0.5 * a.square() * lam[:, None], delta)
    shift = gamma[:, None] * a[..., None]
    shift *= (rv / shift.norm(dim=-1).clamp_min(1e-20)).clamp_max(1)[..., None]
    local = dot(kp)
    forced = torch.tensor([0, 1022, 1023], device=k.device)

    def log_total(logs):
        combined = torch.logaddexp(local, logs)
        combined[:, :, forced] = true[:, :, forced].logsumexp(-1)
        return combined.logsumexp(-1, True)

    log1 = ell - log_total(ell) + (rv + shift.norm(dim=-1)).clamp_min(1e-20).log()
    log2 = (
        (2 * values.norm(dim=-1).amax()).log()
        + ell
        - log_total(loglo)
        + delta
        + (-torch.expm1(-delta)).log()
    )
    beta = torch.logaddexp(log1, log2).amax(1)
    beta[:, forced] = torch.inf
    yield from refine("Tilt r1 adapted", beta, ell, mv[:, None] + shift, (local, vp))


@torch.inference_mode()
def main():
    q, k, v, _ = load_capture(CAPTURE)
    ref = attention_fp32(q, k, v)
    rows = []
    torch.manual_seed(42)
    controls = fier_reference(q, k, v)
    for op in [pages, lod, multipole, vattention]:
        for tag, param, tokens, out in op(q, k, v):
            row = dict(name=tag, setting=param, selected=tokens, **quality(out, ref))
            if param == 32768:
                assert row["relative_l2_pct"] < 0.01
            print(tag, param, round(row["relative_l2_pct"], 3), flush=True)
            rows.append(row)
    LAB.mkdir(exist_ok=True, parents=True)
    (LAB / "paper-controls.json").write_text(
        json.dumps(
            dict(capture=str(CAPTURE), pins=PINS, rows=rows, fier=controls),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()

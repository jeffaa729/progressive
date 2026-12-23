"""Small free-generation quality evaluation, Qwen3-1.7B FP16.

All arms share a dense prompt. Run each selector on complete 4096-token
ranges, then merge the recent suffix exactly in online-softmax units.
Prompt KV streams from host across layers on an 8 GiB GPU. Use for scores
only. Inputs are official LongBench data.zip and RULER validation manifests.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from benchmarks.attention.config import DATA, LAB, MODEL
from benchmarks.attention.dashboard import local_history
from benchmarks.attention.model.decode import index_prompt, merge
from benchmarks.attention.model.qwen3 import finish, model, prefill, project, rms
from benchmarks.attention.model.settings import CHUNK
from benchmarks.attention.model.workloads import decode_answers, questions, score
from kernels.attention._pages import PageBuffers
from kernels.attention.ablations.adaptive_sparse import adaptive_sparse
from kernels.attention.dense.flashattention_base import flashattention_base
from kernels.attention.dense.flashinfer_base import flashinfer_base
from kernels.attention.progressive import progressive
from kernels.attention.sparse.art import ART
from kernels.attention.sparse.quest import Quest
from kernels.attention.sparse.twilight import Twilight

NAMES = [
    "FlashAttention",
    "FlashInfer",
    "Progressive",
    "Adaptive Sparse",
    "ART",
    "Twilight",
    "Quest",
]


def attention(name, q, cache, tail, meta, settings, validate):
    k, v = cache
    if name in NAMES[:2]:
        whole = torch.cat([cache, tail], 1)
        run = flashattention_base if name == NAMES[0] else flashinfer_base
        return run(q, whole[0, None], whole[1, None])()
    n = k.size(0)
    splits = n // CHUNK
    args = (q, k[None], v[None], splits)
    key = settings[name]
    if name in ("Progressive", "Adaptive Sparse"):
        op = PageBuffers(q, k[None], v[None], meta, splits)
        fn = progressive if name == "Progressive" else adaptive_sparse
        fn(op, key)
    elif name == "ART":
        op = ART(*args)
        op(key)
    elif name == "Twilight":
        selector = Twilight(*args)
        selector(max(32, round(n * key[0] / 32768 / 32) * 32), key[1])
        op = selector.gather
    else:
        selector = Quest(*args)
        selector(max(32 * splits, round(n * key / 32768 / 32) * 32))
        op = selector.gather
    if validate:
        assert torch.isfinite(op.out).all()
        packed = op.parts.view(8, 2, -1)
        m, z, a = packed.split([splits, splits, 128 * splits], -1)
        scale = (m - m.amax(-1, True)).exp()
        numerator = (a.view(8, 2, splits, 128) * scale[..., None]).sum(2)
        prefix = numerator / (z * scale).sum(2, True)
        torch.testing.assert_close(
            prefix.view_as(q), op.out.float(), rtol=0.001, atol=0.0001
        )
    return merge(q, *tail, op.parts, splits)


def generate(ids, net, tok, settings, steps):
    layers, emb, norm, tables = net
    n = len(ids)
    cut = n // CHUNK * CHUNK
    assert 2 * CHUNK <= cut <= 32768 and n + steps < 40960
    cache, first = prefill(net, ids)
    indexes = index_prompt(cache, cut)
    sequences = [[first] for _ in NAMES]
    history = torch.empty(
        28, 2, len(NAMES), steps, 8, 128, device="cuda", dtype=torch.half
    )
    for step in range(steps - 1):
        x = emb[torch.tensor([a[-1] for a in sequences], device="cuda")]
        for i, w in enumerate(layers):
            q, k, v = project(x, w, n + step, tables)
            base, meta = cache[i].cuda(), indexes[i].cuda()
            history[i, :, :, step] = torch.stack([k, v])
            out = []
            for j, name in enumerate(NAMES):
                tail = torch.cat((base[:, cut:], history[i, :, j, : step + 1]), 1)
                out.append(
                    attention(
                        name,
                        q[None, j : j + 1],
                        base[:, :cut],
                        tail,
                        meta,
                        settings,
                        step == 0 and i == 0,
                    )
                )
            x = finish(x, torch.cat(out), w)
        logits = F.linear(rms(x, norm), emb)
        assert torch.isfinite(logits).all()
        for seq, t in zip(sequences, logits.argmax(-1).tolist()):
            seq.append(t)
    return decode_answers(tok, NAMES, sequences)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--report", type=Path, default=LAB / "extended.json")
    parser.add_argument("--goal", type=float, default=0.75)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tok = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    net = model(args.model)
    sweep = json.loads(args.report.read_text())["sweep"]
    settings = {
        name: next(r["setting"] for r in sweep[name] if args.goal in r.get("goals", []))
        for name in NAMES[2:]
    }
    record = {
        "model": args.model.name,
        "settings": settings,
        "goal": args.goal,
        "samples": [],
    }
    LAB.mkdir(exist_ok=True, parents=True)
    path = LAB / f"tasks-{args.goal}.json"
    for task, i, prompt, answers in questions(args.data, args.count):
        ids = tok.encode(prompt).ids
        print(task, i, len(ids), answers, flush=True)
        result = generate(ids, net, tok, settings, 12)
        scores = {
            name: max(score(task, p, a) for a in answers) for name, p in result.items()
        }
        record["samples"].append(
            dict(
                task=task,
                index=i,
                tokens=len(ids),
                answers=answers,
                output=result,
                scores=scores,
            )
        )
        path.write_text(json.dumps(record, indent=2))
        print(result, flush=True)

    if history := local_history():
        history.refresh_quality()


if __name__ == "__main__":
    main()

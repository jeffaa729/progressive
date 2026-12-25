"""Build the calibration and held-out traces from local Qwen3 data."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..models.qwen import INPUTS, WEIGHTS, Checkpoint

KEYS = (
    "input_layernorm",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.q_norm",
    "self_attn.k_norm",
    "self_attn.o_proj",
    "post_attention_layernorm",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
DT = torch.float16


def block(state, i):
    return [
        state[f"model.layers.{i}.{k}.weight"].to(device="cuda", dtype=DT) for k in KEYS
    ]


def rms(x, w):
    return (
        x.float() * torch.rsqrt(x.float().square().mean(-1, True) + 1e-6)
    ).half() * w


def rot(a, w, cs):
    a = rms(a.unflatten(-1, (-1, 128)), w)
    left, right = a.chunk(2, -1)
    return a * cs[0] + torch.cat((-right, left), -1) * cs[1]


def tables(pos, cfg):
    angle = torch.outer(
        pos.float(),
        cfg["rope_theta"] ** (-torch.arange(0, 128, 2, device="cuda").float() / 128),
    ).repeat(1, 2)
    return angle.cos().half()[:, None, :], angle.sin().half()[:, None, :]


def finish(x, o, w):
    x = x + F.linear(o, w[6])
    h = rms(x, w[7])
    u = F.silu(F.linear(h, w[8])) * F.linear(h, w[9])
    return x + F.linear(u, w[10]), h, u


def forward(x, w, cs):
    a = rms(x, w[0])
    q = rot(F.linear(a, w[1]), w[4], cs)
    k = rot(F.linear(a, w[2]), w[5], cs)
    v = F.linear(a, w[3]).unflatten(-1, (-1, 128))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        o = (
            F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=True,
                enable_gqa=True,
            )
            .transpose(1, 2)
            .flatten(2)
        )
    out, h, u = finish(x, o, w)
    return out, [z[:, -8:].flatten(0, 1).contiguous().cpu() for z in (a, o, h, u)]


def capture(size):
    net = Checkpoint(size)
    cfg, state = net.config, net.state
    folder = INPUTS / ("columns-" + size)
    folder.mkdir(exist_ok=True)
    data = WEIGHTS / "data"
    bank = np.load(data / "long.npy")
    meta = [
        j
        for j in map(json.loads, (data / "samples.jsonl").read_text().splitlines())
        if j["split"] == "long"
    ]
    assert len(meta) == 16 and all(
        hashlib.sha256(bank[e["row"]].tobytes()).hexdigest() == e["sha256"]
        for e in meta
    )
    ids = torch.from_numpy(bank[:, :1024].astype("int64"))
    x = state["model.embed_tokens.weight"][ids].to("cuda", DT)
    cs = tables(torch.arange(1024, device="cuda"), cfg)
    outmeta = dict(
        model=size,
        revision=(WEIGHTS / ("Qwen3-" + size) / "revision").read_text().strip(),
        contexts=meta,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        replays=[],
    )
    if size == "1.7B":
        captures = [Path.home() / "progress32" / sub for sub in ("", "second", "code")]
        samples = [json.loads((c / "capture.json").read_text()) for c in captures]
        assert all(m["revision"] == outmeta["revision"] for m in samples)
        outmeta["replays"] = samples
        xx = state["model.embed_tokens.weight"][
            torch.tensor([s["generated"][:-1] for s in samples])
        ].to("cuda", DT)
        tlong = tables(torch.arange(32767, 32775, device="cuda"), cfg)
    worstq = 0.0
    start = time.monotonic()
    for i in range(cfg["num_hidden_layers"]):
        w = block(state, i)
        x, act = forward(x, w, cs)
        if size == "1.7B":
            traces = [
                torch.load(c / f"layer{i}.pt", mmap=True, weights_only=True)
                for c in captures
            ]
            a = rms(xx, w[0])
            q = rot(
                torch.cat(
                    [F.linear(row, w[1]) for row in a.view(-1, 1, a.size(-1))]
                ).view_as(a),
                w[4],
                tlong,
            )
            refq = torch.stack([r[0] for r in traces]).cuda()
            worstq = max(worstq, float((q.float() - refq).norm() / refq.float().norm()))
            o = torch.stack([r[2] for r in traces]).cuda().flatten(2)
            rows = [
                finish(t, v, w)
                for t, v in zip(xx.reshape(-1, 1, 2048), o.reshape(-1, 1, 2048))
            ]
            xx, h, u = [torch.cat(items).view(3, 8, -1) for items in zip(*rows)]
            act = [
                torch.cat([s, t.flatten(0, 1).cpu()]) for s, t in zip(act, (a, o, h, u))
            ]
        assert all(torch.isfinite(a).all() for a in act)
        torch.save(act, folder / f"{i}.pt")
        if i % 6 == 0 or i + 1 == cfg["num_hidden_layers"]:
            print(
                size,
                i + 1,
                tuple(act[-1].shape),
                round(time.monotonic() - start, 2),
                "32K Q rel drift",
                worstq,
                flush=True,
            )
    outmeta["max_q_drift"] = worstq
    (folder / "inputs.json").write_text(json.dumps(outmeta, indent=2))


def run():
    for size in ("1.7B", "4B"):
        capture(size)

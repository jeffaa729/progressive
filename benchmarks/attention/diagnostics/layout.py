"""Isolate SparQ key layout on the same captured 32K queries across layers.

Sum of per-layer medians includes ranking and attention. Keep this diagnostic
apart from whole-model latency because the inputs are frozen layer captures.
"""

import json
from functools import partial

import torch

from benchmarks.attention.config import CAPTURE, LAB
from benchmarks.attention.metrics import (
    attention_fp32,
    cuda_bench,
    graph_cases,
    load_capture,
    quality,
)
from benchmarks.attention.model.settings import ARMS
from kernels.attention._pages import PageBuffers, build_index
from kernels.attention.dense.flashattention_base import flashattention_base
from kernels.attention.progressive import progressive
from kernels.attention.sparse.quest import Quest
from kernels.attention.sparse.sparq import SparQ


@torch.inference_mode()
def measure(i):
    q, k, v, _ = load_capture(CAPTURE.with_name(f"layer{i}.pt"))
    ref = attention_fp32(q, k, v)
    quest = Quest(q, k, v)
    op = PageBuffers(q, k, v, build_index(k, v))
    single = SparQ(q, k, v, transpose=False)
    double = SparQ(q, k, v, transpose=True)
    cases = {"FA2": flashattention_base(q, k, v)}
    layout_gap = {}
    for arm, (method, f, r) in ARMS.items():
        budget = round(f * 32768)
        if method == "SparQ":
            cases[arm] = partial(single, budget, r)
            cases[arm + "T"] = partial(double, budget, r)
            x, y = cases[arm](), cases[arm + "T"]()
            a, b = single.select(budget, r)[0], double.select(budget, r)[0]
            layout_gap[arm] = dict(
                **quality(x, y),
                differing_elements=int((x != y).sum()),
                differing_sorted_ids=int((a.sort().values != b.sort().values).sum()),
            )
        if method == "Quest":
            cases[arm] = partial(quest, budget)
        if method == "Progressive":
            cases[arm] = partial(progressive, op, f)
    out = {}
    for name, run in cases.items():
        out[name] = quality(run(), ref)
        if name.startswith("P"):
            out[name]["exact_pct"] = 100 * op.used.float().mean().item() / 128
    times = cuda_bench(graph_cases(cases), repeats=32, warmup=4, seed=172 + i)
    for name, row in out.items():
        row.update(times[name])
        if name in layout_gap:
            row["layout_gap"] = layout_gap[name]
    return out


if __name__ == "__main__":
    torch.set_num_threads(4)
    layers = {}
    for i in range(2, 28):
        layers[i] = measure(i)
        print(
            i,
            round(layers[i]["S1"]["median_us"]),
            round(layers[i]["S1T"]["median_us"]),
            flush=True,
        )
    summary = {
        name: sum(layer[name]["median_us"] for layer in layers.values()) / 1000
        for name in layers[2]
    }
    print(summary)
    (LAB / "layout.json").write_text(
        json.dumps(dict(layers=layers, summary=summary, settings=ARMS))
    )

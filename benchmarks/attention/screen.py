"""One 32K decode query. Use --diagnostics for the broad reference sweep."""

import argparse
import json
from datetime import datetime, timezone
from functools import partial
from importlib import import_module

import torch

from benchmarks.attention.config import CAPTURE, LAB
from benchmarks.attention.diagnostics.official import PINS, official
from benchmarks.attention.metrics import (
    attention_fp32,
    cuda_bench,
    graph_cases,
    load_capture,
    quality,
)
from kernels.attention._pages import PageBuffers, build_index
from kernels.attention.dense.flashattention_base import flashattention_base
from kernels.attention.progressive import progressive
from kernels.attention.sparse.quest import Quest
from kernels.attention.sparse.sparq import SparQ

GOALS = [0.1, 0.25, 0.5, 0.75, 1, 2, 5, 10, 15, 20, 30, 40, 50]
BUDGET = [1024, 2048, 4096, 8192, 16384, 24576, 32768]


@torch.no_grad()
def main(diagnostics=False):
    q, k, v, _ = load_capture(CAPTURE)
    ref = attention_fp32(q, k, v)
    quest = Quest(q, k, v)
    sparq = SparQ(q, k, v)
    op = PageBuffers(q, k, v, build_index(k, v))
    rows = {}
    cases = {}
    controls = []

    def add(name, param, fn, n=None, r=0, cap=None):
        key = str(len(rows))
        y = fn()
        err = quality(y, ref)
        used = op.used.float().mean().item() / 128 if n is None else n / 32768
        extra = {"Quest": 1 / 16, "SparQ": r / 256, "Progressive": 3 / 32}.get(
            name, 0.0
        )
        rows[key] = dict(
            name=name,
            setting=param,
            exact=used * 100,
            logical=(used + extra) * 100,
            cap=cap,
            **err,
        )
        cases[key] = fn
        return y

    add("FA2", "dense", flashattention_base(q, k, v), 32768)
    budgets = [256, 512, 1024, 2048, 3072, 4096, 5120, 7168, 8192, 12288]
    ranks = [16, 32]
    thresholds = [0.0, 0.02, 0.0487, 0.075, 0.1, 0.2, 0.4, 0.65]
    caps = BUDGET[:-1]
    goals = [5, 10, 15, 20, 25, 30, 40]
    repeats = 16
    if diagnostics:
        flashinfer = import_module("kernels.attention.dense.flashinfer_base")
        add("FlashInfer", "dense", flashinfer.flashinfer_base(q, k, v), 32768)
        caps = BUDGET
        budgets = sorted(
            set(BUDGET + [i * 1024 for i in range(1, 33)] + [256, 512, 25696, 6144])
        )
        ranks = [16, 32, 72, 96]
        thresholds = [
            0.0,
            0.005700753070414066,
            0.01,
            0.03,
            0.1,
            0.3,
            1.0,
            *torch.logspace(-4, 0, 65).tolist(),
        ]
        goals = GOALS
        repeats = 48
    for n in budgets:
        for name, r in [("Quest", 0), *(("SparQ", r) for r in ranks)]:
            fn = partial(quest, n) if name == "Quest" else partial(sparq, n, r)
            y = add(name, [n, r], fn, n, r, n if n in BUDGET else None)
            if diagnostics and n in BUDGET and r in (0, 32, 72):
                upstream = official(name, q, k, v, n, r)
                controls.append(
                    dict(
                        name=name,
                        n=n,
                        r=r,
                        **quality(upstream, ref),
                        variant_gap=quality(y, upstream)["relative_l2_pct"],
                    )
                )
                if n == 32768:
                    assert controls[-1]["relative_l2_pct"] < 0.2, controls[-1]
    for n in caps:
        add(
            "Progressive",
            [0.0057, n],
            partial(progressive, op, 0.0057, cap=n // 256),
            cap=n,
        )
        assert op.used.max() <= n // 256
    for t in thresholds:
        add("Progressive", t, partial(progressive, op, t))
        if t == 0:
            assert list(rows.values())[-1]["relative_l2_pct"] < 0.1
    print(f"32K decode | {len(rows)} settings | {repeats} repeats | {q.shape}")
    # Interleave the full grid of captured forwards, including online selection.
    stats = cuda_bench(graph_cases(cases), repeats=repeats, warmup=3)
    for key, row in rows.items():
        row.update(stats[key])
    table = []
    print(f"FA2 {rows['0']['median_us']:.1f} us")
    print("L2 cap      Progressive        Quest        SparQ    vs Quest   vs SparQ")
    for goal in goals:
        winners = {}
        for name in ("Progressive", "Quest", "SparQ"):
            candidates = [
                i
                for i, a in rows.items()
                if a["name"] == name and a["relative_l2_pct"] <= goal
            ]
            winners[name] = min(
                candidates, key=lambda i: rows[i]["median_us"], default=None
            )
        table.append([goal, winners])
        times = [rows[i]["median_us"] if i else None for i in winners.values()]
        latency = [f"{t:10.1f} us" if t else "            —" for t in times]
        speed = [
            f"{t / times[0]:9.3f}x" if times[0] and t else "         —"
            for t in times[1:]
        ]
        print(f"{goal:5g}%    " + " ".join(latency + speed))
    report = dict(
        data="Qwen3-1.7B · layer 13 · 32768",
        device=torch.cuda.get_device_name(),
        pins=PINS if diagnostics else {},
        repeats=repeats,
        timestamp=datetime.now(timezone.utc).isoformat(),
        rows=rows,
        controls=controls,
        matched=table,
        budgets=BUDGET if diagnostics else budgets,
    )
    LAB.mkdir(parents=True, exist_ok=True)
    path = LAB / ("budgets.json" if diagnostics else "screen.json")
    path.write_text(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", action="store_true")
    main(parser.parse_args().diagnostics)

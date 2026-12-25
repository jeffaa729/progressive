"""One 32K decode query. Use --diagnostics for the broad reference sweep."""

import argparse
import json
from datetime import datetime, timezone
from functools import partial
from importlib import import_module
from statistics import mean

import torch

from benchmarks.attention.baselines import PINS as KERNEL_PINS
from benchmarks.attention.baselines import SOURCES, add_baselines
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


def match_caps(rows, methods, goals):
    """Choose the fastest measured median per method under each inclusive L2 cap."""
    table = []
    for goal in goals:
        winners = {}
        for name in methods:
            eligible = (
                i
                for i, row in rows.items()
                if row["name"] == name and row["relative_l2_pct"] <= goal
            )
            winners[name] = min(
                eligible, key=lambda i: rows[i]["median_us"], default=None
            )
        table.append([goal, winners])
    return table


@torch.no_grad()
def main(diagnostics=False, *, extra_cases=None):
    q, k, v, _ = load_capture(CAPTURE)
    ref = attention_fp32(q, k, v)
    op = PageBuffers(q, k, v, build_index(k, v))
    rows = {}
    cases = {}
    controls = []
    sources = dict(SOURCES)

    def add(name, param, fn, n=None, r=0, cap=None, usage=None, metadata_bytes=0):
        key = str(len(rows))
        y = fn()
        err = quality(y, ref)
        if name == "S²ANTA-Prop":
            # A fixed seed for graph timing, paired seed sweep for quality and V coverage.
            results, fractions = [], []
            for seed in range(42, 47):
                out, _, counts = usage.forward(param, seed, True)
                if seed == 42:
                    torch.testing.assert_close(
                        y, out.unsqueeze(1), atol=1e-4, rtol=1e-3
                    )
                results.append(quality(out.unsqueeze(1), ref))
                fractions.append(counts.float().mean().item() / k.size(1))
            err = {key: mean(row[key] for row in results) for key in err}
            err["seed_l2_pct"] = [row["relative_l2_pct"] for row in results]
            err["seed_start"] = 42
            used = mean(fractions)
            logical = (1 + used) / 2
        elif name == "FIER":
            used = n / k.size(1)
            # Two independent gathers per KV head. Count the bit and two FP16 extrema per group.
            logical = 2 * used + (1 + 32 / 32) / 32
        elif name == "Twilight":
            used = usage.counts.float().mean().item() / k.size(1)
            # Per-query ragged gathers and packed K scoring follow shared bounds.
            logical = 2 * used + 1 / 16 + param[0] / k.size(1) * 68 / 512
        else:
            state = usage or op
            used = (
                state.used.float().mean().item() / state.pages
                if n is None
                else n / k.size(1)
            )
            extra = {
                "Quest": 1 / 16,
                "SparQ": r / 256,
                "Progressive": 3 / 32,
                "Block Sparse": 1 / 32,
            }.get(name, 0.0)
            logical = used + extra + metadata_bytes / (k.nbytes + v.nbytes)
        full_kv = n == k.size(1) and name in ("Quest", "Block Sparse", "FIER")
        if full_kv or (name == "ART" and param == 0):
            assert err["relative_l2_pct"] < 0.1, (name, err)
        rows[key] = dict(
            name=name,
            setting=param,
            exact=used * 100,
            logical=logical * 100,
            cap=cap,
            **err,
        )
        cases[key] = fn
        return y

    add("FA2", "dense", flashattention_base(q, k, v), 32768)
    thresholds = [
        0.0,
        0.0057,
        0.015,
        0.02,
        0.03,
        0.0487,
        0.075,
        0.1,
        0.15,
        0.2,
        0.3,
        0.4,
        0.65,
        0.9,
    ]
    caps = BUDGET[:-1]
    goals = [1, 5, 10, 15, 20, 25, 30, 40]
    repeats = 16
    if diagnostics:
        quest = Quest(q, k, v)
        sparq = SparQ(q, k, v)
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
                if n in BUDGET and r in (0, 32, 72):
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
    else:
        add_baselines(q, k, v, add)
        if extra_cases is not None:
            sources.update(extra_cases(q, k, v, add))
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
    methods = ["Progressive", "Quest", "SparQ"] if diagnostics else list(sources)
    table = match_caps(rows, methods, goals)
    print("L2 cap  " + " ".join(f"{name:>14}" for name in methods) + "   µs")
    for goal, winners in table:
        values = [
            f"{rows[i]['median_us']:14.1f}" if i is not None else f"{'—':>14}"
            for i in winners.values()
        ]
        print(f"{goal:5g}%  " + " ".join(values))
    report = dict(
        data="Qwen3-1.7B · layer 13 · 32768",
        device=torch.cuda.get_device_name(),
        pins=PINS if diagnostics else KERNEL_PINS,
        sources={} if diagnostics else sources,
        repeats=repeats,
        timestamp=datetime.now(timezone.utc).isoformat(),
        rows=rows,
        controls=controls,
        matched=table,
        budgets=BUDGET
        if diagnostics
        else sorted({r["setting"][0] for r in rows.values() if r["name"] == "Quest"}),
    )
    LAB.mkdir(parents=True, exist_ok=True)
    path = LAB / ("budgets.json" if diagnostics else "screen.json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, allow_nan=False))
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", action="store_true")
    main(parser.parse_args().diagnostics)

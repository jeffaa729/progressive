"""Measure complete query paths at multiple error budgets on one captured query."""

from functools import partial
from importlib.metadata import version

import torch

from benchmarks.attention.metrics import quality
from kernels.attention.ablations.adaptive_sparse import adaptive_sparse
from kernels.attention.dense.flashinfer_base import flashinfer_base
from kernels.attention.progressive import progressive
from kernels.attention.sparse.art import ART
from kernels.attention.sparse.quest import Quest
from kernels.attention.sparse.sparq import SparQ
from kernels.attention.sparse.twilight import Twilight

GOALS = [0.1, 0.25, 0.5, 0.75, 1, 2, 5, 10]


def verify_twilight(t, q, k, v, n, p):
    pages, ids, counts = t.select_tokens(n, p)
    token = pages[:, None, :].expand(-1, 2, -1).gather(-1, ids // 16) * 16 + ids % 16
    mask = torch.arange(n, device=q.device) < counts[..., None]
    dense = torch.zeros(8, 2, k.size(1), device=q.device, dtype=torch.bool)
    dense.scatter_(2, token, mask)
    s = q.view(8, 2, 128).float() @ k[0].transpose(0, 1).float().mT / 128**0.5
    return (
        s.masked_fill(~dense, -torch.inf).softmax(-1) @ v[0].transpose(0, 1).float()
    ).view_as(q)


def verify_art(a, q, k, v):
    pos = torch.arange(k.size(1), device=q.device).view(1, a.splits, -1)
    keep = (pos.flip(-1) % (a.pages * 32) < a.used[..., None] * 32).view(8, 1, -1)
    s = q.view(8, 2, 128).float() @ k[0].transpose(0, 1).float().mT / 128**0.5
    return (
        s.masked_fill(~keep, -torch.inf).softmax(-1) @ v[0].transpose(0, 1).float()
    ).view_as(q)


def add_comparisons(q, k, v, op, ref, cases, report, opts, selected_reference):
    report["environment"]["flashinfer"] = version("flashinfer-python")
    results = report["results"]
    art = ART(q, k, v, opts.splits, opts.warps)
    twilight = Twilight(q, k, v, opts.splits, opts.warps)
    quest = Quest(q, k, v, opts.splits, opts.warps)
    sparq = SparQ(q, k, v, opts.splits, opts.warps)
    cases["FlashInfer"] = flashinfer_base(q, k, v)
    results["FlashInfer"] = quality(cases["FlashInfer"](), ref)
    assert results["FlashInfer"]["worst_head_pct"] < 0.1
    assert quality(art(0.0), ref)["worst_head_pct"] < 0.1
    assert quality(adaptive_sparse(op, -1.0), ref)["worst_head_pct"] < 0.1
    assert quality(twilight(32768, 1.01), ref)["worst_head_pct"] < 0.1
    print("Checking sparse outputs and scanning budgets", flush=True)
    metadata = op.refine_args[6]
    for name, run in [
        ("ART", partial(art, 0.01)),
        ("Adaptive Sparse", partial(adaptive_sparse, op, 0.01)),
        ("Twilight", partial(twilight, 24576, 0.95)),
    ]:
        out = run().clone()
        if name == "ART":
            expected = verify_art(art, q, k, v)
        elif name == "Twilight":
            expected = verify_twilight(twilight, q, k, v, 24576, 0.95)
        else:
            expected = selected_reference(q, k, v, metadata, op.order, op.used, False)
        check = quality(out, expected)
        assert check["worst_head_pct"] < 0.1, (name, check)
        report.setdefault("verification", {})[name] = check

    budgets = sorted(
        set([i * 1024 for i in range(1, 33)] + [opts.quest_tokens, opts.sparq_tokens])
    )
    grid = {
        "Progressive": (
            partial(progressive, op),
            sorted(set(torch.logspace(-4, -0.3, 60).tolist() + [opts.threshold])),
        ),
        "Adaptive Sparse": (
            partial(adaptive_sparse, op),
            torch.logspace(-4, -0.3, 60).tolist(),
        ),
        "ART": (art, torch.logspace(-5, 0, 60).tolist()),
        "Quest": (quest, budgets),
        "SparQ": (partial(sparq, channels=opts.sparq_channels), budgets),
        "Twilight": (
            twilight,
            [
                (n, p)
                for n in (8192, 16384, 24576, 28672, 32768)
                for p in (
                    0.9,
                    0.95,
                    0.98,
                    0.99,
                    0.995,
                    0.9975,
                    0.999,
                    0.9995,
                    0.9999,
                    1.0,
                )
            ],
        ),
    }
    sweep = report["sweep"] = {}
    # Retain the lowest logical read operating point meeting each measured ceiling.
    for name, (fn, params) in grid.items():
        rows = []
        for param in params:
            args = param if isinstance(param, tuple) else (param,)
            run = partial(fn, *args)
            out = run()
            row = quality(out, ref)
            if name in ("Progressive", "Adaptive Sparse", "ART"):
                used = art.used if name == "ART" else op.used
                exact = used.float().mean().item() / op.pages
                logical = exact
            elif name == "Twilight":
                exact = twilight.counts.float().mean().item() / 32768
                # Two query heads read separate exact lists. Each shortlist key
                # costs 64 packed bytes plus two half scalars per KV group.
                logical = 2 * exact + args[0] / 32768 * 68 / 512
            else:
                exact = param / 32768
                logical = exact + (opts.sparq_channels / 256 if name == "SparQ" else 0)
            row.update(
                setting=param, exact_kv_pct=100 * exact, logical_pct=100 * logical
            )
            rows.append((row, run))
        chosen = {}
        for goal in GOALS:
            ok = [i for i, (r, _) in enumerate(rows) if r["relative_l2_pct"] <= goal]
            if ok:
                i = min(
                    ok,
                    key=lambda i: (
                        rows[i][0]["logical_pct"],
                        rows[i][0]["relative_l2_pct"],
                    ),
                )
                chosen.setdefault(i, []).append(goal)
        sweep[name] = [r for r, _ in rows]
        for i, goals in chosen.items():
            row, fn = rows[i]
            key = f"{name}@{i}"
            cases[key] = fn
            row["goals"] = goals
            results[key] = row
        print(name, len(chosen), "selected", flush=True)
    report["goals"] = GOALS


def finalize(report):
    results = report["results"]
    for name, rows in report.get("sweep", {}).items():
        for i, row in enumerate(rows):
            if "goals" in row:
                results.pop(f"{name}@{i}")
                if 0.75 in row["goals"] and name in (
                    "ART",
                    "Twilight",
                    "Adaptive Sparse",
                ):
                    results[name] = row

"""Compare a preselected prefix and host-checked progressive steps under soft budgets."""

import csv
from time import perf_counter_ns

import numpy as np
import torch
import torch.nn.functional as F

from ..kernels.budget import PrefixGraphs
from ..kernels.layout import Columns
from ..kernels.selection import Selector
from ..kernels.stream import stream
from ..models.qwen import Checkpoint
from . import RESULTS
from .quality import errors


def run():
    w, cal, held = Checkpoint("1.7B").case(13, "Down")
    x = cal[:1].clone()
    cols = Columns.pack(w)
    sel = Selector.calibrate(w, cal)
    steps = PrefixGraphs(x, cols, sel)
    scratch = torch.empty(96 * 1024**2, dtype=torch.uint8, device="cuda")
    worker = torch.cuda.Stream()
    worker.wait_stream(torch.cuda.current_stream())
    single = []
    with torch.cuda.stream(worker):
        for end in steps.ends:
            stream(x, cols, sel.select(x), end)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=worker):
                result = stream(x, cols, sel.select(x), end)
            single.append((g, result))
    torch.cuda.current_stream().wait_stream(worker)

    def prepare(row):
        x.copy_(row)
        scratch.zero_()
        torch.cuda.current_stream().synchronize()

    def fixed(i):
        graph, value = single[i]
        start = perf_counter_ns()
        graph.replay()
        torch.cuda.current_stream().synchronize()
        return value, steps.ends[i], [(perf_counter_ns() - start) / 1000]

    base = []
    increments = []
    for row in cal[:48]:
        prepare(row)
        y, end, t = steps.evaluate(float("inf"), [0] * 4)
        torch.testing.assert_close(
            y, F.linear(x.float(), w.float()), atol=0.001, rtol=0.001
        )
        increments.append(np.diff([0] + t))
        times = []
        for i in range(4):
            prepare(row)
            times.append(fixed(i)[2][0])
        base.append(times)
    fixed_cost = np.percentile(base[8:], 90, axis=0)
    step_cost = np.percentile(increments[8:], 90, axis=0)
    print("p90 single / increments", fixed_cost, step_cost)
    with (RESULTS / "deadline.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "budget_us",
                "mode",
                "load_pct",
                "median_us",
                "p95_us",
                "within_pct",
                "l2_pct",
            ]
        )
        for budget in (100, 200, 300, 400, 500, 700, 1000):
            chosen = max(
                [i for i, c in enumerate(fixed_cost) if c <= budget], default=0
            )
            rows = {"fixed": [], "progressive": []}
            for i, row in enumerate(held):
                gold = F.linear(row[None].float(), w.float())
                for mode in list(rows)[:: 1 if i % 2 else -1]:
                    prepare(row)
                    y, k, t = (
                        fixed(chosen)
                        if mode == "fixed"
                        else steps.evaluate(budget, step_cost)
                    )
                    rows[mode].append(
                        (100 * k / x.size(1), t[-1], float(errors(y, gold).item()))
                    )
            for mode, values in rows.items():
                pct, elapsed, l2 = np.array(values).T
                stats = [
                    budget,
                    mode,
                    pct.mean(),
                    np.median(elapsed),
                    np.percentile(elapsed, 95),
                    100 * (elapsed <= budget).mean(),
                    l2.mean(),
                ]
                out.writerow(stats)
                print(*stats)

"""Measure dense cuBLAS, full packed stream, and online selection plus sparse streaming."""

import csv
from functools import partial
from statistics import median

from ..baselines.reference import dense, exact_order
from ..kernels.layout import Columns
from ..kernels.selection import Selector
from ..kernels.stream import stream
from ..models.qwen import OPS, Checkpoint
from . import RESULTS
from .timing import measure


def bench_case(w, calib, x, bits):
    sel = Selector.calibrate(w, calib)
    cols = Columns.pack(w, bits)
    n = x.shape[1]
    ids = sel.select(x)
    cases = {
        "dense_fp16": partial(dense, x, w),
        "full_stream": partial(stream, x, cols, None, n),
        "select": partial(sel.select, x),
        "exact_select": partial(exact_order, x, sel),
        "preselected50": partial(stream, x, cols, ids, n // 2),
    }
    for pct in (25, 50, 60, 80, 100):

        def online(p=pct):
            return stream(x, cols, sel.select(x), n * p // 100)

        cases["bucket" + str(pct)] = online
    ts = measure(cases)
    return dict(
        **ts,
        vs_dense=ts["dense_fp16"] / ts["bucket50"],
        vs_layout=ts["full_stream"] / ts["bucket50"],
    )


def run():
    rows = []
    for size in ("1.7B", "4B"):
        net = Checkpoint(size)
        for layer in (net.layers // 2 - 1, 0, net.layers - 1):
            for op in OPS:
                w, calib, held = net.case(layer, op)
                for batch in [1, 8] if layer == net.layers // 2 - 1 else [1]:
                    x = held[-batch:]
                    for bits in (16, 4):
                        row = dict(
                            size=size,
                            layer=layer,
                            op=op,
                            m=w.shape[0],
                            n=w.shape[1],
                            batch=batch,
                            bits=bits,
                            **bench_case(w, calib, x, bits),
                        )
                        rows.append(row)
                        if batch == 1 and bits == 16:
                            print(
                                size,
                                layer,
                                op,
                                *[
                                    round(row[k], 2)
                                    for k in (
                                        "dense_fp16",
                                        "select",
                                        "preselected50",
                                        "bucket50",
                                        "vs_dense",
                                    )
                                ],
                                flush=True,
                            )
            with (RESULTS / "speed.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    for bits in (16, 4):
        for batch in (1, 8):
            group = [r for r in rows if r["bits"] == bits and r["batch"] == batch]
            print(
                "median",
                bits,
                batch,
                {
                    k: round(median(r[k] for r in group), 3)
                    for k in ["select", "exact_select", "vs_dense", "vs_layout"]
                },
                flush=True,
            )

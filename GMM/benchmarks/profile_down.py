"""Profile the 50% Down path. Match TEAL's saved tile and the original FP16 output.

Use python GMM/run.py profile_down for latency and python -m
GMM.benchmarks.profile_down under Nsight Systems for graph-node timings.
"""

import csv
import json
import random
from functools import partial
from statistics import median

import torch
import torch.nn.functional as F

from ..baselines.upstream import PINS, teal, teal_module
from ..kernels.layout import Columns
from ..kernels.selection import Selector
from ..kernels.stream import _columns, stream
from ..models.qwen import Checkpoint
from . import RESULTS
from .down import CONFIG, bucket, rel

COUNT = 3072


def prefix(x, cols, ids):
    """Stop at the FP32 partials, with the original 8-way split."""
    parts = x.new_empty((1, 8, 2048), dtype=torch.float32)
    _columns[(32, 8, 1)](
        x,
        cols.data,
        None,
        ids,
        parts,
        0,
        COUNT,
        2048,
        6144,
        64,
        16,
        8,
        False,
        ids is not None,
        num_warps=2,
    )
    return parts


def cases_for_down():
    w, cal, h = Checkpoint("1.7B").case(13, "Down")
    x = h[-1:].contiguous()
    assert x.shape == (1, 6144) and w.shape == (2048, 6144)
    cols = Columns.pack(w)
    selector = Selector.calibrate(w, cal)
    order = selector.select(x)
    mask = torch.zeros_like(x, dtype=torch.bool).scatter_(
        1, order[:, :COUNT].long(), True
    )
    masked = x * mask
    ref = F.linear(masked.float(), w.float())
    conf = json.loads(CONFIG.read_text())
    assert conf["pins"] == PINS
    kernel = teal_module()["splitk_sparse_gemv_kernel"]
    kernel.configs = [kernel.configs[conf["configs"]["TEAL_50"]]]
    official, gate = teal(x, cols.data.T, cal, 50)
    # Replay exactly our chosen columns through the same masked-load kernel.
    matched = partial(
        official.func, masked[:, None], cols.data.T, 0.0, official.args[-1]
    )
    print(
        "TEAL",
        kernel.configs[0],
        int(gate.sum()),
        "Bucket",
        int(mask.sum()),
        "overlap",
        int((mask & gate).sum()),
        flush=True,
    )
    # Physical order and the list of selected pairs are independent controls.
    # Prepacking is a diagnostic only, never included as a deployable method.
    perm = order[0].long()
    packed_x = x.index_select(1, perm)
    packed_w = Columns(cols.data.index_select(0, perm), None, 2048)
    linear = torch.arange(6144, dtype=torch.int32, device=x.device).view(1, -1)
    sorted_ids = order.clone()
    sorted_ids[:, :COUNT] = order[:, :COUNT].sort().values
    cases = {
        "teal": official,
        "teal_matched": matched,
        "bucket": partial(bucket, x, cols, selector, COUNT),
        "select": partial(selector.select, x),
        "select_columns": lambda: prefix(x, cols, selector.select(x)),
        "select_merge": lambda: stream(x, cols, selector.select(x), COUNT),
        "preselected": lambda: stream(x, cols, order, COUNT).half(),
        "columns": partial(prefix, x, cols, order),
        "columns_sorted": partial(prefix, x, cols, sorted_ids),
        "packed_id": partial(prefix, packed_x, packed_w, linear),
        "packed_direct": partial(prefix, packed_x, packed_w, None),
    }
    for name, fn in cases.items():
        out = fn()
        if name == "select":
            assert torch.equal(out, order)
            continue
        if out.shape == (1, 8, 2048):
            out = out.sum(1)
        target = F.linear((x * gate).float(), w.float()) if name == "teal" else ref
        assert rel(out, target) < (0.6 if name.startswith("teal") else 0.04), name
    return cases


def profile(trace):
    cases = cases_for_down()
    worker = torch.cuda.Stream()
    worker.wait_stream(torch.cuda.current_stream())
    graphs = {}
    with torch.cuda.stream(worker):
        for name, fn in cases.items():
            ref = fn().clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=worker):
                out = fn()
            graph.replay()
            if name.startswith("teal"):
                assert rel(out, ref) < 0.6
            else:
                torch.testing.assert_close(out, ref)
            graphs[name] = (graph, out)
    torch.cuda.current_stream().wait_stream(worker)
    scratch = torch.empty(96 * 1024**2, dtype=torch.uint8, device="cuda")
    names = list(cases)
    if trace:
        names = [
            "teal",
            "bucket",
            "teal_matched",
            "preselected",
            "columns",
            "columns_sorted",
            "packed_id",
            "packed_direct",
        ]
    n = 64 if trace else 384
    rng = random.Random(822)
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(len(names) * n)
    ]
    for a, b in events:
        a.record()
        b.record()
    for _ in range(24):
        for key in names:
            scratch.zero_()
            graphs[key][0].replay()
    torch.cuda.synchronize()
    records = []
    if trace:
        torch.cuda.cudart().cudaProfilerStart()
    for i in range(n):
        if i % 2 == 0:
            rng.shuffle(names)
        else:
            names.reverse()
        for key in names:
            a, b = events[len(records)]
            scratch.zero_()
            a.record()
            graphs[key][0].replay()
            b.record()
            records.append((i, key, a, b))
    torch.cuda.synchronize()
    if trace:
        torch.cuda.cudart().cudaProfilerStop()
    table = [{} for _ in range(n)]
    with (RESULTS / ("down_trace.csv" if trace else "down_profile.csv")).open(
        "w", newline=""
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["round", "method", "us"])
        for i, key, a, b in records:
            t = 1000 * a.elapsed_time(b)
            table[i][key] = t
            writer.writerow([i, key, t])
    for key in names:
        print(key, round(median(r[key] for r in table), 3))
    for k, j in [
        ("bucket", "teal"),
        ("bucket", "preselected"),
        ("preselected", "columns"),
        ("packed_id", "packed_direct"),
        ("columns", "packed_id"),
        ("columns", "columns_sorted"),
        ("select_merge", "select_columns"),
        ("bucket", "select_merge"),
    ]:
        if k in names and j in names:
            print(k, j, round(median(r[k] - r[j] for r in table), 3))


def run():
    profile(False)


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    profile(True)

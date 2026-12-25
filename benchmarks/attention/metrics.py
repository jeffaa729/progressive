"""GPU timing and attention quality checks, independent of the tested kernels."""

from __future__ import annotations

import random
import statistics

import torch


def graph_cases(cases):
    """Keep online selection inside each graph and check its first replay."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    with torch.cuda.stream(stream):
        for name, run in cases.items():
            expected = run().clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = run()
            graph.replay()
            torch.testing.assert_close(result, expected, rtol=1e-3, atol=1e-4)
            graphs[name] = graph.replay
    torch.cuda.current_stream().wait_stream(stream)
    return graphs


def percentile(series, pct):
    a = sorted(series)
    k = (len(a) - 1) * pct / 100
    lo = int(k)
    return a[lo] + (k - lo) * (a[min(lo + 1, len(a) - 1)] - a[lo])


@torch.no_grad()
def cuda_bench(cases, *, repeats=24, warmup=6, seed=175, evict_mib=96):
    """Callables enqueue one forward on the current stream. Times in microseconds."""
    assert torch.cuda.is_available() and cases and repeats > 0 and warmup > 0
    rng = random.Random(seed)
    buf = torch.empty(evict_mib * 1024**2, device="cuda", dtype=torch.uint8)
    for fn in cases.values():
        for _ in range(warmup):
            fn()
    torch.cuda.synchronize()
    names = list(cases)
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats * len(names))
    ]
    for a, b in pairs:
        a.record()
        b.record()
    torch.cuda.synchronize()
    logs = []
    for i in range(repeats):
        if i % 2 == 0:
            rng.shuffle(names)
        else:
            names.reverse()
        for name in names:
            a, b = pairs[len(logs)]
            if evict_mib:
                buf.zero_()
            a.record()
            cases[name]()
            b.record()
            logs.append((name, a, b))
    torch.cuda.synchronize()
    times = {n: [] for n in cases}
    for n, a, b in logs:
        times[n].append(a.elapsed_time(b) * 1000)
    return {
        n: {
            "p10_us": percentile(v, 10),
            "median_us": statistics.median(v),
            "p90_us": percentile(v, 90),
            "samples_us": v,
        }
        for n, v in times.items()
    }


def quality(output, reference):
    assert output.shape == reference.shape
    x, ref = output.float(), reference.float()
    assert x.isfinite().all() and ref.isfinite().all()
    diff = x - ref
    heads = diff.norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)
    return {
        "relative_l2_pct": (100 * diff.norm() / ref.norm().clamp_min(1e-12)).item(),
        "worst_head_pct": 100 * heads.max().item(),
        "abs_max": diff.abs().max().item(),
    }


def load_capture(path, *, step=0, context=32768, device="cuda"):
    """Read a saved (query, stacked KV, output) trace into BS HD layout."""
    query, cache, out = torch.load(path, weights_only=True, map_location="cpu")
    assert 0 <= step < len(query) and 0 < context <= cache.size(1)
    q = query[step : step + 1].unsqueeze(0).to(device)
    k, v = [c[:context].unsqueeze(0).contiguous().to(device) for c in cache]
    return q, k, v, out[step : step + 1].unsqueeze(0).to(device)


def attention_fp32(q, k, v):
    """Single-query GQA, output [B,1,H,D] with FP32 accumulators."""
    batch, _n, h, d = k.shape
    assert q.size(1) == 1 and q.size(2) % h == 0 and v.shape == k.shape
    queries = q.float().reshape(batch, h, -1, d)
    scores = queries @ k.float().transpose(1, 2).transpose(2, 3) / d**0.5
    return (scores.softmax(-1) @ v.float().transpose(1, 2)).reshape_as(q)

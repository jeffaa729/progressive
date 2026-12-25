"""Interleaved CUDA graphs. Separate warm-up, cache eviction and timed work."""

import random
import statistics

import torch


def measure(cases, repeats=16, evict_mib=96, seed=822):
    graphs = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for name, fn in cases.items():
            fn()
            fn()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                y = fn()
            g.replay()
            graphs[name] = (g, y)
    torch.cuda.current_stream().wait_stream(stream)
    scratch = torch.empty(evict_mib * 1024**2, dtype=torch.uint8, device="cuda")
    names = list(cases)
    pairs = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(repeats * len(cases))
    ]
    for a, b in pairs:
        a.record()
        b.record()
    torch.cuda.synchronize()
    records = []
    rng = random.Random(seed)
    for i in range(repeats):
        if i % 2 == 0:
            rng.shuffle(names)
        else:
            names.reverse()
        for name in names:
            scratch.zero_()
            a, b = pairs[len(records)]
            a.record()
            graphs[name][0].replay()
            b.record()
            records.append((name, a, b))
    torch.cuda.synchronize()
    return {
        key: statistics.median(
            a.elapsed_time(b) * 1000 for name, a, b in records if name == key
        )
        for key in cases
    }

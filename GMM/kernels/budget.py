"""Soft time budgets for a complete output. Common boundaries keep all rows in sync.

The first CUDA graph computes the order and initial sum. Later graphs reuse
the order and add disjoint columns. Wall time includes host synchronization.
"""

from time import perf_counter_ns

import torch

from .stream import stream


class PrefixGraphs:
    def __init__(self, x, cols, selector, stages=4):
        assert x.size(1) >= stages >= 1
        self.x = x
        # Captured graphs retain pointers to these allocations across replays.
        self.cols = cols
        self.selector = selector
        self.y = torch.empty(
            (len(x), cols.outputs), dtype=torch.float32, device=x.device
        )
        self.order = torch.empty_like(x, dtype=torch.int32)
        self.graphs = []
        self.ends = [x.size(1) * i // stages for i in range(1, stages + 1)]
        worker = torch.cuda.Stream()
        worker.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(worker):
            start = 0
            for end in self.ends:

                def step():
                    if start == 0:
                        self.order.copy_(selector.select(x))
                        self.y.copy_(stream(x, cols, self.order, end))
                    else:
                        self.y.add_(stream(x, cols, self.order, end, start))

                step()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=worker):
                    step()
                self.graphs.append(g)
                start = end
        torch.cuda.current_stream().wait_stream(worker)

    def evaluate(self, budget_us, estimate_us):
        assert len(estimate_us) == len(self.graphs)
        times = []
        launch = perf_counter_ns()
        for i, g in enumerate(self.graphs):
            if i and times[-1] + estimate_us[i] > budget_us:
                break
            g.replay()
            torch.cuda.current_stream().synchronize()
            times.append((perf_counter_ns() - launch) / 1000)
        return self.y, self.ends[len(times) - 1], times

"""Mid-layer ablations of optional rotation and low-rank correction."""

import csv

import torch
import torch.nn.functional as F

from ..kernels.layout import Columns
from ..kernels.refinement import compensate, fit_rotation, low_rank, rotate
from ..kernels.selection import Selector
from ..kernels.stream import stream
from ..models.qwen import Checkpoint
from . import RESULTS
from .quality import errors
from .timing import measure


def run():
    torch.manual_seed(738)
    with (RESULTS / "enhancements.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["size", "layer", "projection", "pct", "mode", "mean_l2_pct", "us"]
        )
        for size in ("1.7B", "4B"):
            net = Checkpoint(size)
            layer = net.layers // 2 - 1
            for op in ("Q", "Gate", "Down"):
                w, cal, x = net.case(layer, op)
                gold = F.linear(x.float(), w.float())
                base = Selector.calibrate(w, cal)
                cols = Columns.pack(w)
                basis = fit_rotation(cal)
                wr = rotate(w, basis)
                sr = Selector.calibrate(wr, rotate(cal, basis))
                rotated = Columns.pack(wr)
                pair = low_rank(w)
                for pct in (25, 50):
                    k = x.size(1) * pct // 100

                    def fwd(a, mode):
                        if mode == "rotation64":
                            z = rotate(a, basis)
                            return stream(z, rotated, sr.select(z), k)
                        order = base.select(a)
                        y = stream(a, cols, order, k)
                        if mode == "svd32":
                            y = y + compensate(a, order, k, pair)
                        return y

                    labels = ["bucket", "rotation64", "svd32"]
                    times = measure({m: (lambda m=m: fwd(x[-1:], m)) for m in labels})
                    for m in labels:
                        writer.writerow(
                            [
                                size,
                                layer,
                                op,
                                pct,
                                m,
                                float(errors(fwd(x, m), gold).mean()),
                                times[m],
                            ]
                        )
                f.flush()
                print(size, op, flush=True)

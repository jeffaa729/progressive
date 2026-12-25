"""Held-out local projection errors for reference order and eight buckets."""

import csv

import torch
import torch.nn.functional as F

from ..baselines.reference import exact_order, reference
from ..kernels.layout import Columns
from ..kernels.selection import Selector
from ..kernels.stream import stream
from ..models.qwen import OPS, Checkpoint
from . import RESULTS


def errors(value, gold):
    return 100 * (value - gold).norm(dim=-1) / gold.norm(dim=-1).clamp_min(1e-12)


def run():
    writerows = []
    for size in ("1.7B", "4B"):
        net = Checkpoint(size)
        for layer in range(net.layers):
            activations = net.activations(layer)
            for op, (_, slot) in OPS.items():
                w = net.projection(layer, op)
                a = activations[slot]
                x = a[64:]
                sel = Selector.calibrate(w, a[:64])
                buckets = sel.select(x)
                exact = exact_order(x, sel)
                gold = F.linear(x.float(), w.float())
                fp16 = Columns.pack(w)
                int4 = Columns.pack(w, 4)
                for pct in (25, 50, 60, 80, 100):
                    k = x.shape[1] * pct // 100
                    y = stream(x, fp16, buckets, k)
                    y4 = stream(x, int4, buckets, k)
                    optimal = reference(x, w, exact, k)
                    if pct == 100:
                        assert errors(y, gold).max() < 0.01
                    values = torch.stack(
                        [errors(t, gold) for t in (optimal, y, y4)]
                    ).cpu()
                    for name, part in [("1K", values[:, :64]), ("32K", values[:, 64:])]:
                        if part.numel() == 0:
                            continue
                        for j, label in enumerate(("exact16", "bucket16", "bucket4")):
                            writerows.append(
                                [
                                    size,
                                    layer,
                                    op,
                                    name,
                                    pct,
                                    label,
                                    float(part[j].mean()),
                                    float(part[j].quantile(0.95)),
                                ]
                            )
            if layer % 7 == 0 or layer + 1 == net.layers:
                print(size, layer + 1, flush=True)
                with (RESULTS / "quality.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        [
                            "model",
                            "layer",
                            "op",
                            "context",
                            "load_pct",
                            "method",
                            "mean_l2_pct",
                            "p95_l2_pct",
                        ]
                    )
                    writer.writerows(writerows)

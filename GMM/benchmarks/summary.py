"""Aggregate separate single-projection and teacher-forced decoder measurements."""

import csv
from statistics import geometric_mean, mean, median

from . import RESULTS


def rows(name):
    with (RESULTS / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def run():
    speed = rows("speed")
    for batch in ("1", "8"):
        cases = [
            float(r["vs_dense"])
            for r in speed
            if r["batch"] == batch and r["bits"] == "16"
        ]
        print(f"FP16 projections, B={batch}, keep 50%, median {median(cases):.3f}x")
    decode = rows("decode")
    ref = mean(float(r["mean_ms"]) for r in decode if r["policy"] == "dense")
    print("Qwen3-1.7B teacher-forced decode")
    print("policy       ms/step    speedup   PPL    top1 agreement")
    for name in dict.fromkeys(r["policy"] for r in decode):
        group = [r for r in decode if r["policy"] == name]
        assert len({r["steps"] for r in group}) == 1
        ms = mean(float(r["mean_ms"]) for r in group)
        ppl = geometric_mean(float(r["ppl"]) for r in group)
        agree = mean(float(r["agreement_pct"]) for r in group)
        print(f"{name:10s} {ms:8.2f} {ref / ms:9.2f}x {ppl:6.2f} {agree:7.2f}%")

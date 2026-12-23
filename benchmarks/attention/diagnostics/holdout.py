"""Replay frozen error-sweep settings on disjoint 32K prompts, one query per layer."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import torch

from benchmarks.attention.config import CAPTURES, LAB
from benchmarks.attention.dashboard import local_history
from benchmarks.attention.metrics import (
    attention_fp32,
    load_capture,
    percentile,
    quality,
)
from kernels.attention._pages import PageBuffers, build_index
from kernels.attention.ablations.adaptive_sparse import adaptive_sparse
from kernels.attention.dense.flashattention_base import flashattention_base
from kernels.attention.dense.flashinfer_base import flashinfer_base
from kernels.attention.progressive import progressive
from kernels.attention.sparse.art import ART
from kernels.attention.sparse.quest import Quest
from kernels.attention.sparse.sparq import SparQ
from kernels.attention.sparse.twilight import Twilight


def evaluate(path, report):
    q, k, v, _ = load_capture(path)
    ref = attention_fp32(q, k, v)
    args = (report["splits"], report["warps"])
    op = PageBuffers(q, k, v, build_index(k, v), *args)
    selectors = {
        "Progressive": partial(progressive, op),
        "Adaptive Sparse": partial(adaptive_sparse, op),
        "ART": ART(q, k, v, *args),
        "Quest": Quest(q, k, v, *args),
        "SparQ": partial(
            SparQ(q, k, v, *args), channels=report["results"]["SparQ"]["channels"]
        ),
        "Twilight": Twilight(q, k, v, *args),
    }
    errors = {}
    for name, run in selectors.items():
        errors[name] = {}
        for row in report["sweep"][name]:
            if "goals" in row:
                x = row["setting"]
                output = run(*x) if isinstance(x, list) else run(x)
                e = quality(output, ref)
                for g in row["goals"]:
                    errors[name][g] = e
    for name, fn in [
        ("FlashAttention", flashattention_base),
        ("FlashInfer", flashinfer_base),
    ]:
        e = quality(fn(q, k, v)(), ref)
        errors[name] = dict.fromkeys(report["goals"], e)
    return errors


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=LAB / "extended.json")
    parser.add_argument(
        "--prompts",
        nargs="+",
        type=Path,
        default=[CAPTURES, CAPTURES / "code"],
    )
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    report = json.loads(args.report.read_text())

    def digest(folder):
        return json.loads((folder / "capture.json").read_text())["prompt_sha256"]

    ids = [digest(p) for p in args.prompts]
    assert len(set(ids + [digest(Path(report["capture"]).parent)])) == len(ids) + 1
    samples = []
    for p in args.prompts:
        print(p, flush=True)
        for i in range(28):
            samples.append(evaluate(p / f"layer{i}.pt", report))
    summary = {}
    for name in samples[0]:
        summary[name] = {}
        for g in report["goals"]:
            values = [s[name][g]["relative_l2_pct"] for s in samples if g in s[name]]
            if values:
                summary[name][g] = dict(
                    n=len(values),
                    passed=sum(x <= g for x in values),
                    median=percentile(values, 50),
                    p95=percentile(values, 95),
                    worst=max(values),
                )
        print(name, summary[name].get(0.75))
    result = dict(
        source=hashlib.sha256(args.report.read_bytes()).hexdigest(),
        prompts=ids,
        summary=summary,
        samples=samples,
    )
    (LAB / "holdout.json").write_text(json.dumps(result, indent=2))

    if history := local_history():
        history.refresh_quality()


if __name__ == "__main__":
    main()

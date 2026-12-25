"""One FP16 Qwen3 Down, layer 13. Run python GMM/run.py down under Ubuntu.

Prebuild and warm the baseline kernels first. Time selection through FP16
output in interleaved CUDA graphs. Profile memory in a separate NCU run.
"""

import csv
import json
import subprocess
import sys
from functools import partial

import torch
import torch.nn.functional as F

from ..baselines.reference import dense
from ..baselines.upstream import PINS, teal, teal_module, wina
from ..kernels.layout import Columns
from ..kernels.selection import Selector
from ..kernels.stream import stream
from ..models.qwen import Checkpoint
from . import RESULTS
from .timing import measure

RATIOS = (25, 50, 75, 100)
CONFIG = RESULTS / "down_configs.json"
RAW = RESULTS / "down_ncu.csv"


def rel(out, ref):
    return float((out.float().view_as(ref) - ref).norm() / ref.norm()) * 100


def bucket(x, cols, selector, count):
    return stream(x, cols, selector.select(x), count).half()


def prepare(profile=False):
    w, cal, held = Checkpoint("1.7B").case(13, "Down")
    x = held[-1:].contiguous()
    assert x.shape == (1, 6144) and w.shape == (2048, 6144)
    packed = Columns.pack(w)
    cases = {}
    records = {}
    ref = F.linear(x.float(), w.float())

    def register(name, fn, mask):
        out = fn().reshape_as(ref)
        assert out.dtype == x.dtype and out.isfinite().all()
        gap = rel(out, F.linear(x.float() * mask, w.float()))
        assert gap < 0.6, (name, gap)
        cases[name] = fn
        records[name] = dict(
            columns=int(mask.sum()),
            load_pct=float(mask.float().mean()) * 100,
            l2_pct=rel(out, ref),
            masked_ref_gap_pct=gap,
        )

    register("Dense", partial(dense, x, w), torch.ones_like(x, dtype=torch.bool))
    autotuner = teal_module()["splitk_sparse_gemv_kernel"]
    configs = autotuner.configs
    choices = json.loads(CONFIG.read_text())["configs"] if profile else {}
    for p in RATIOS:
        tag = "TEAL_" + str(p)
        if profile:
            autotuner.configs = [configs[choices[tag]]]
        register(tag, *teal(x, packed.data.T, cal, p))
        if not profile:
            choices[tag] = configs.index(autotuner.best_config)
    autotuner.configs = configs
    for p in RATIOS:
        register("WINA_" + str(p), *wina(x, w, p))
    if not profile:
        CONFIG.write_text(
            json.dumps(
                dict(
                    pins=PINS,
                    configs=choices,
                    device=torch.cuda.get_device_name(),
                    torch=torch.__version__,
                ),
                indent=2,
            )
        )
        baseline = measure(cases, repeats=32)
        print("Baseline medians (us)", baseline, flush=True)
        (RESULTS / "down_baselines.json").write_text(
            json.dumps(
                {tag: dict(**records[tag], us=t) for tag, t in baseline.items()},
                indent=2,
            )
        )
    selector = Selector.calibrate(w, cal)
    order = selector.select(x).long()
    assert torch.equal(
        order.sort().values, torch.arange(x.shape[-1], device=x.device)[None]
    )
    for p in RATIOS:
        n = x.size(-1) * p // 100
        mask = torch.zeros_like(x, dtype=torch.bool).scatter_(1, order[:, :n], True)
        register("Bucket_" + str(p), partial(bucket, x, packed, selector, n), mask)
    return cases, records


def profile_reads():
    cases, _ = prepare(profile=True)
    scratch = torch.empty(96 * 1024**2, device="cuda", dtype=torch.uint8)
    for name, fn in cases.items():
        fn()
        scratch.zero_()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        with torch.cuda.nvtx.range(name):
            fn()
            torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()


def read_counts(names):
    counts = dict.fromkeys(names, 0)
    with RAW.open() as f:
        reader = csv.DictReader(line for line in f if line.startswith('"'))
        ranges = next(k for k in reader.fieldnames if "Push/Pop_Range" in k)
        for row in reader:
            if row["ID"]:
                # The outer range owns nested CUB radix-sort kernels as well.
                name = row[ranges].split("<default domain>:", 1)[1].split(":", 1)[0]
                counts[name] += int(row["dram__bytes_read.sum"].replace(",", ""))
    assert all(counts.values()), counts
    return counts


def run():
    cases, rows = prepare()
    timings = measure(cases, repeats=64)
    (RESULTS / "down_timing.json").write_text(
        json.dumps({k: dict(**r, us=timings[k]) for k, r in rows.items()}, indent=2)
    )
    print("Profiling DRAM reads", flush=True)
    subprocess.run(
        [
            "ncu",
            "--profile-from-start",
            "off",
            "--cache-control",
            "none",
            "--nvtx",
            "--print-nvtx-rename",
            "kernel",
            "--metrics",
            "dram__bytes_read.sum",
            "--csv",
            "--page",
            "raw",
            "--print-units",
            "base",
            "--log-file",
            str(RAW),
            sys.executable,
            "-m",
            "GMM.benchmarks.down",
        ],
        cwd=RESULTS.parents[1],
        check=True,
    )
    summarize(rows, timings)


def summarize(rows, timings):
    counts = read_counts(rows)
    with (RESULTS / "down.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "method",
                "columns",
                "load_pct",
                "l2_pct",
                "masked_ref_gap_pct",
                "us",
                "speedup",
                "dram_bytes",
                "dram_mib",
            ]
        )
        for name, row in rows.items():
            writer.writerow(
                [
                    name,
                    *row.values(),
                    timings[name],
                    timings["Dense"] / timings[name],
                    counts[name],
                    counts[name] / 2**20,
                ]
            )
    print((RESULTS / "down.csv").read_text())


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    profile_reads()

"""Profile one 1.7B Down projection. Each NCU range includes selection and merge."""

import subprocess
import sys

import torch

from ..kernels.layout import Columns
from ..kernels.selection import Selector
from ..kernels.stream import stream
from ..models.qwen import Checkpoint
from . import RESULTS, counters


def profile():
    w, cal, held = Checkpoint("1.7B").case(13, "Down")
    x = held[-1:]
    s = Selector.calibrate(w, cal)
    evict = torch.empty(96 * 1024**2, device="cuda", dtype=torch.uint8)
    for bits in (16, 4):
        cols = Columns.pack(w, bits)
        for pct in (25, 50, 60, 80, 100):
            k = x.shape[1] * pct // 100
            for _ in range(3):
                stream(x, cols, s.select(x), k)
            evict.zero_()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            stream(x, cols, s.select(x), k)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            print(bits, pct, k * cols.column_bytes, flush=True)


def run():
    subprocess.run(
        [
            "ncu",
            "--profile-from-start",
            "off",
            "--metrics",
            "dram__bytes_read.sum,dram__bytes_write.sum",
            "--csv",
            "--page",
            "raw",
            "--print-units",
            "base",
            "--log-file",
            str(RESULTS / "ncu.csv"),
            sys.executable,
            "-m",
            "GMM.benchmarks.traffic",
        ],
        check=True,
        cwd=RESULTS.parents[1],
    )
    counters.run()
    print((RESULTS / "traffic.csv").read_text())


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    profile()

"""Offline quantile calibration and online column selection on CUDA."""

import ctypes as ct
import hashlib
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache
def load_compactor(capability):
    src = Path(__file__).with_name("bucket.cu")
    arch = "".join(map(str, capability))
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    lib = src.parents[1] / ".build" / f"bucket-{arch}-{digest}.so"
    lib.parent.mkdir(exist_ok=True)
    if not lib.exists():
        subprocess.run(
            [
                "nvcc",
                "-O3",
                "-std=c++17",
                f"-arch=sm_{arch}",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                str(src),
                "-o",
                str(lib),
            ],
            check=True,
        )
    kernel = ct.CDLL(str(lib)).compact
    kernel.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_int, ct.c_void_p]
    kernel.restype = ct.c_int
    return kernel


@dataclass
class Selector:
    norms: torch.Tensor
    cuts: torch.Tensor

    @classmethod
    def calibrate(cls, w, calibration):
        norms = w.float().norm(dim=0).contiguous()
        values = calibration.float().abs() * norms
        levels = torch.arange(7, 0, -1, device=w.device).float() / 8
        return cls(norms, torch.quantile(values.flatten(), levels).contiguous())

    def scores(self, x):
        return x.float().abs() * self.norms

    def select(self, x):
        assert (
            x.ndim == 2 and x.is_cuda and x.is_contiguous() and x.dtype == torch.float16
        )
        b, n = x.shape
        assert (
            b > 0
            and 0 < n <= 16384
            and self.norms.shape == (n,)
            and self.cuts.shape == (7,)
        )
        assert all(
            t.device == x.device and t.is_contiguous() and t.dtype == torch.float32
            for t in (self.norms, self.cuts)
        )
        with torch.cuda.device(x.device):
            order = torch.empty_like(x, dtype=torch.int32)
            compact = load_compactor(torch.cuda.get_device_capability(x.device))
            code = compact(
                x.data_ptr(),
                self.norms.data_ptr(),
                self.cuts.data_ptr(),
                order.data_ptr(),
                b,
                n,
                torch.cuda.current_stream().cuda_stream,
            )
            if code:
                raise RuntimeError(f"CUDA bucket launch error {code}")
            return order

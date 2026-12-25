"""Bindings to Twilight and its Flash-TopK submodule for FP16 D128 decode."""

import ctypes
import hashlib
import shutil
import subprocess
from pathlib import Path

import torch
from flashinfer.jit.env import FLASHINFER_INCLUDE_DIR


def load_ops(source, cache):
    """Compile the two upstream CUDA templates once per source tree and GPU."""
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    shim = Path(__file__).with_suffix(".cu")
    includes = [source / "csrc/include", source / "flash-topk-attention/csrc/include"]
    digest = hashlib.sha256(shim.read_bytes())
    for directory in includes:
        for path in sorted(directory.glob("*.cuh")):
            digest.update(path.read_bytes())
    digest.update(str(FLASHINFER_INCLUDE_DIR).encode())
    digest.update(subprocess.check_output([nvcc, "--version"]))
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / f"twilight-{arch}-{digest.hexdigest()[:16]}.so"
    if not lib.exists():
        subprocess.run(
            [
                nvcc,
                "-O3",
                "-std=c++20",
                f"-arch={arch}",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                *(f"-I{p}" for p in [*includes, FLASHINFER_INCLUDE_DIR]),
                str(shim),
                "-o",
                str(lib),
            ],
            check=True,
        )
    ops = ctypes.CDLL(str(lib))
    ptr = ctypes.c_void_p
    ops.bounds.argtypes = [ptr] * 7 + [ctypes.c_int, ptr]
    ops.prune.argtypes = [
        ptr,
        ptr,
        ptr,
        ctypes.c_uint,
        ctypes.c_float,
        ctypes.c_uint,
        ptr,
    ]
    return ops


class PageSelector:
    """FTKA scores each query head; adjacent heads share their highest bounds."""

    def __init__(self, ops, q, k, page):
        assert q.shape == (1, 1, 16, 128) and k.shape == (1, 32768, 8, 128)
        assert q.dtype == k.dtype == torch.float16 and page in (16, 32)
        self.ops = ops
        self.q = q.contiguous()
        self.page = page
        pages = k.view(-1, page, 8, 128)
        self.lo, self.hi = [
            x.transpose(0, 1).contiguous() for x in torch.aminmax(pages, dim=1)
        ]
        n = len(pages)
        self.scores = q.new_empty(8, 2, n)
        opts = dict(device=q.device, dtype=torch.int32)
        self.ids = torch.arange(8 * n, **opts).view(8, n).repeat_interleave(2, dim=0)
        self.indptr = torch.arange(17, **opts) * n
        self.lens = torch.ones(16, **opts)

    def bounds(self):
        status = self.ops.bounds(
            self.q.data_ptr(),
            self.hi.data_ptr(),
            self.lo.data_ptr(),
            self.scores.data_ptr(),
            self.ids.data_ptr(),
            self.indptr.data_ptr(),
            self.lens.data_ptr(),
            16,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"FTKA CUDA status {status}")
        return self.scores

    def select(self, tokens):
        logits = self.bounds().amax(1)
        return logits.topk(tokens // self.page, dim=-1, sorted=False).indices


def prune(ops, scores, threshold):
    """Return original shortlist offsets and dynamic per-head lengths on device."""
    probs = scores.softmax(-1, dtype=torch.float32).contiguous()
    ids = torch.empty_like(probs, dtype=torch.int32)
    counts = torch.empty(probs.shape[:-1], dtype=torch.int32, device=scores.device)
    status = ops.prune(
        probs.data_ptr(),
        ids.data_ptr(),
        counts.data_ptr(),
        counts.numel(),
        threshold,
        probs.shape[-1],
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"Twilight CUDA status {status}")
    return ids, counts

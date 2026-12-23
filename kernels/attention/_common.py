"""Shared FP32 online softmax, Split-KV reduction and decode buffers.

Each CTA handles two query heads for one KV range. The last CTA for each
KV head merges the ranges in FP32 and writes the two FP16 output vectors.
"""

import torch
import triton
import triton.language as tl

PAGES = 1024
PAGE = 32
D = 128
GROUPS = 8


@triton.jit
def dot(x, q):
    return tl.sum(x.to(tl.float32) * q[None, :], 1)


@triton.jit
def online_page(q, k, v, m, z, a):
    """Return updated online softmax state and the page's contribution."""
    s = dot(k, q)
    new_m = tl.maximum(m, tl.max(s, 0))
    scale = tl.exp(m - new_m)
    p = tl.exp(s - new_m)
    dz = tl.sum(p, 0)
    da = tl.sum(v * p[:, None], 0)
    return new_m, scale * z + dz, scale * a + da, dz, da


@triton.jit
def _combine(S, g, h: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr):
    r = tl.arange(0, triton.next_power_of_2(SPLITS))
    d = tl.arange(0, D)
    base = S + (g * 2 + h) * SPLITS * (D + 2)
    m = tl.load(base + r, r < SPLITS, -float("inf"))
    z = tl.load(base + SPLITS + r, r < SPLITS, 0.0)
    a = tl.load(
        base + 2 * SPLITS + r[:, None] * D + d[None, :], (r < SPLITS)[:, None], 0.0
    )
    scale = tl.exp(m - tl.max(m, 0))
    return tl.sum(a * scale[:, None], 0) / tl.sum(z * scale, 0)


@triton.jit
def finish(
    OUT,
    PARTS,
    DONE,
    g,
    split,
    m0,
    z0,
    a0,
    m1,
    z1,
    a1,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    d = tl.arange(0, D)
    if SPLITS == 1:
        tl.store(OUT + g * 2 * D + d, a0 / z0)
        tl.store(OUT + (g * 2 + 1) * D + d, a1 / z1)
    else:
        base = PARTS + g * 2 * SPLITS * (D + 2)
        other = base + SPLITS * (D + 2)
        tl.store(base + split, m0)
        tl.store(base + SPLITS + split, z0)
        tl.store(base + 2 * SPLITS + split * D + d, a0)
        tl.store(other + split, m1)
        tl.store(other + SPLITS + split, z1)
        tl.store(other + 2 * SPLITS + split * D + d, a1)
        # Publish each range once. The last CTA merges all FP32 partials.
        tl.debug_barrier()
        ticket = tl.atomic_add(DONE + g, 1, sem="acq_rel", scope="gpu")
        if ticket == SPLITS - 1:
            tl.debug_barrier()
            y0 = _combine(PARTS, g, 0, D, SPLITS)
            y1 = _combine(PARTS, g, 1, D, SPLITS)
            tl.store(OUT + g * 2 * D + d, y0)
            tl.store(OUT + (g * 2 + 1) * D + d, y1)
            tl.atomic_xchg(DONE + g, 0, sem="release", scope="gpu")


class DecodeBuffers:
    """Reusable buffers for sequential calls on one CUDA stream."""

    def __init__(self, q, k, v, splits=8, warps=2):
        assert 1 <= splits <= 64 and k.size(1) % (PAGE * splits) == 0
        assert q.shape == (1, 1, 16, D)
        assert k.shape == v.shape == (1, k.size(1), GROUPS, D)
        assert all(
            t.device == q.device
            and t.is_cuda
            and t.is_contiguous()
            and t.dtype == torch.float16
            for t in (q, k, v)
        )
        self.splits = splits
        self.warps = warps
        self.pages = k.size(1) // (PAGE * splits)
        assert self.pages >= 16 and self.pages & (self.pages - 1) == 0
        self.out = torch.empty_like(q)
        self.parts = torch.empty(
            (GROUPS, 2, splits, D + 2), device=q.device, dtype=torch.float32
        )
        self.done = torch.zeros(GROUPS, device=q.device, dtype=torch.int32)
        self.args = q, k, v, self.out, self.parts, self.done
        self.grid = (GROUPS * splits,)

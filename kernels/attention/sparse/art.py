"""ART-style recent-first termination (arXiv 2606.00024, Algorithm 1).

Triton adaptation for split GQA. Probe every eighth FP32 accumulator channel
per query and require five consecutive stable tiles for both heads locally.
The reference CUDA detector uses the leading thread's MMA fragment.
"""

import torch
import triton
import triton.language as tl

from .._common import GROUPS, D, DecodeBuffers, finish, online_page


@triton.jit
def _stable(x, y, d, tau, phi):
    a = tl.where(d % 8 == 0, x, 0.0)
    b = tl.where(d % 8 == 0, y, 0.0)
    delta = tl.sum((a - b) * (a - b), 0)
    norm = tl.sqrt(tl.sum(a * a, 0) * tl.sum(b * b, 0))
    return (delta < tau * tau) & (norm > 0) & (tl.sum(a * b, 0) > (1.0 - phi) * norm)


@triton.jit
def _art(
    Q,
    K,
    V,
    OUT,
    PARTS,
    DONE,
    USED,
    tau,
    phi,
    P: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    g = tl.program_id(0) % 8
    split = tl.program_id(0) // 8
    d = tl.arange(0, D)
    q0 = tl.load(Q + g * 2 * D + d).to(tl.float32) * 0.08838834764831845
    q1 = tl.load(Q + (g * 2 + 1) * D + d).to(tl.float32) * 0.08838834764831845
    m0, m1 = -float("inf"), -float("inf")
    z0, z1 = 0.0, 0.0
    a0 = tl.full([D], 0.0, tl.float32)
    a1 = tl.full([D], 0.0, tl.float32)
    i = 0
    streak = 0
    while (i < P) & (streak < 5):
        j = (split + 1) * P - 1 - i
        off = ((j * 32 + tl.arange(0, 32))[:, None] * 8 + g) * D + d[None, :]
        k = tl.load(K + off)
        v = tl.load(V + off).to(tl.float32)
        m0, z0, b0, _, _ = online_page(q0, k, v, m0, z0, a0)
        m1, z1, b1, _, _ = online_page(q1, k, v, m1, z1, a1)
        stable = _stable(a0, b0, d, tau, phi) & _stable(a1, b1, d, tau, phi)
        streak = tl.where(stable, streak + 1, 0)
        a0, a1 = b0, b1
        i += 1
    tl.store(USED + g * SPLITS + split, i)
    finish(OUT, PARTS, DONE, g, split, m0, z0, a0, m1, z1, a1, D, SPLITS)


class ART(DecodeBuffers):
    def __init__(self, q, k, v, splits=8, warps=2):
        super().__init__(q, k, v, splits, warps)
        self.used = torch.empty((GROUPS, splits), device=q.device, dtype=torch.int32)

    def __call__(self, tau=1e-5, phi=1e-3):
        _art[self.grid](
            *self.args,
            self.used,
            tau,
            phi,
            self.pages,
            D,
            self.splits,
            num_warps=self.warps,
            num_stages=1,
        )
        return self.out

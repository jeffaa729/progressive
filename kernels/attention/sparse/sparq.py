"""SparQ for GQA decode with a sequence-contiguous second copy of K.

Select channels by combined query magnitude, estimate token probabilities,
then blend exact top-k attention with the mean V using the retained mass.
"""

import torch
import triton
import triton.language as tl

from .._common import D, GROUPS
from ._gather import Gather


@triton.jit
def _estimate(
    Q,
    K_T,
    IDX,
    LOGITS,
    TRANSPOSED: tl.constexpr,
    R: tl.constexpr,
    PAD: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    g = tl.program_id(0) % HEADS
    j = tl.program_id(0) // HEADS * TILE + tl.arange(0, TILE)
    d = tl.arange(0, DIM)
    q = Q + g * 2 * DIM
    norm0 = tl.sum(tl.abs(tl.load(q + d).to(tl.float32)), 0)
    norm1 = tl.sum(tl.abs(tl.load(q + DIM + d).to(tl.float32)), 0)
    r = tl.arange(0, PAD)
    ix = tl.load(IDX + g * R + r, r < R, 0).to(tl.int32)
    a = tl.load(q + ix, r < R, 0.0).to(tl.float32)
    b = tl.load(q + DIM + ix, r < R, 0.0).to(tl.float32)
    # Adjust the softmax temperature by the retained fraction of the L1 norm.
    s0 = tl.sqrt(DIM * tl.sum(tl.abs(a), 0) / tl.maximum(norm0, 1e-20))
    s1 = tl.sqrt(DIM * tl.sum(tl.abs(b), 0) / tl.maximum(norm1, 1e-20))
    if TRANSPOSED:
        ptr = K_T + (g * DIM + ix[:, None]) * N + j[None, :]
    else:
        ptr = K_T + (j[None, :] * HEADS + g) * DIM + ix[:, None]
    k = tl.load(ptr, r[:, None] < R, 0.0).to(tl.float32)
    z0 = tl.sum(k * a[:, None], 0) / tl.maximum(s0, 1e-20)
    z1 = tl.sum(k * b[:, None], 0) / tl.maximum(s1, 1e-20)
    tl.store(LOGITS + g * 2 * N + j, z0)
    tl.store(LOGITS + (g * 2 + 1) * N + j, z1)


class SparQ:
    def __init__(self, q, k, v, splits=8, warps=2, *, transpose=True):
        self.gather = Gather(q, k, v, splits, warps, fp32=True)
        self.q = q.view(GROUPS, 2, D)
        self.transpose = transpose
        self.kt = k[0].permute(1, 2, 0).contiguous() if transpose else k
        self.mean_v = v[0].mean(0, dtype=torch.float32).view(GROUPS, 1, D)
        self.logits = torch.empty(
            (GROUPS, 2, k.size(1)), device=q.device, dtype=torch.float32
        )

    def select(self, tokens, channels):
        n = self.logits.size(-1)
        assert 0 < channels <= D and 0 < tokens <= n
        magnitudes = self.q.abs().sum(1, dtype=torch.float32)
        ix = magnitudes.topk(channels, sorted=False).indices
        _estimate[(GROUPS * n // 128,)](
            self.q,
            self.kt,
            ix,
            self.logits,
            self.transpose,
            channels,
            triton.next_power_of_2(channels),
            n,
            GROUPS,
            D,
            128,
        )
        prob = self.logits.softmax(-1)
        ids = prob.sum(1).topk(tokens, sorted=False).indices
        return ids, prob

    def __call__(self, tokens, channels):
        ids, prob = self.select(tokens, channels)
        out = self.gather.run(ids, 1)
        mass = prob.gather(2, ids[:, None].expand(-1, 2, -1)).sum(-1, True)
        return torch.lerp(self.mean_v, out.view_as(self.q), mass).half().view_as(out)

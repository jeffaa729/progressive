"""Quest-style global page selection for a pair of queries per KV head.

Cache per-channel key bounds once. Rank pages across the whole context
by the larger of the two query bounds, then gather the selected KV.
"""

import torch
import triton
import triton.language as tl

from .._common import D, GROUPS
from ._gather import Gather


@triton.jit
def _bounds(Q, LO, HI, SCORES, N: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr):
    g = tl.program_id(0) % HEADS
    j = tl.program_id(0) // HEADS * 32 + tl.arange(0, 32)
    d = tl.arange(0, DIM)
    off = (g * N + j[:, None]) * DIM + d[None, :]
    lo = tl.load(LO + off).to(tl.float32)
    hi = tl.load(HI + off).to(tl.float32)
    q0 = tl.load(Q + g * 2 * DIM + d).to(tl.float32)
    q1 = tl.load(Q + (g * 2 + 1) * DIM + d).to(tl.float32)
    s0 = tl.sum(tl.where(q0[None, :] >= 0, hi, lo) * q0[None, :], 1)
    s1 = tl.sum(tl.where(q1[None, :] >= 0, hi, lo) * q1[None, :], 1)
    tl.store(SCORES + g * N + j, tl.maximum(s0, s1))


class Quest:
    def __init__(self, q, k, v, splits=8, warps=2, page_size=16):
        self.gather = Gather(q, k, v, splits, warps)
        self.q = q
        self.page_size = page_size
        assert k.size(1) % (32 * page_size) == 0
        keys = k.view(-1, page_size, GROUPS, D)
        self.lo = keys.amin(1).transpose(0, 1).contiguous()
        self.hi = keys.amax(1).transpose(0, 1).contiguous()
        self.scores = torch.empty(
            (GROUPS, keys.size(0)), device=q.device, dtype=torch.float32
        )

    def select(self, tokens):
        n = self.scores.size(1)
        assert 0 < tokens <= n * self.page_size and tokens % self.page_size == 0
        _bounds[(GROUPS * n // 32,)](
            self.q, self.lo, self.hi, self.scores, n, GROUPS, D, num_warps=2
        )
        return self.scores.topk(tokens // self.page_size, sorted=False).indices

    def __call__(self, tokens):
        return self.gather.run(self.select(tokens), self.page_size)

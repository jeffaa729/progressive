"""Gather selected pages or tokens directly in the split-KV softmax kernel.

Each tile reads 32 tokens, sharing both K and V across the two GQA queries.
Quest passes page IDs. SparQ passes token IDs with a page size of one.
"""

import torch
import triton
import triton.language as tl

from .._common import D, GROUPS, PAGE, DecodeBuffers, finish, online_page


@triton.jit
def _gather(
    Q,
    K,
    V,
    OUT,
    PARTS,
    DONE,
    IDS,
    count,
    PAGE_SIZE: tl.constexpr,
    SPLITS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    TILE: tl.constexpr,
):
    g = tl.program_id(0) % HEADS
    split = tl.program_id(0) // HEADS
    d = tl.arange(0, DIM)
    q0 = tl.load(Q + g * 2 * DIM + d).to(tl.float32) * 0.08838834764831845
    q1 = tl.load(Q + (g * 2 + 1) * DIM + d).to(tl.float32) * 0.08838834764831845
    m0, m1 = -float("inf"), -float("inf")
    z0, z1 = 0.0, 0.0
    a0 = tl.full([DIM], 0.0, tl.float32)
    a1 = tl.full([DIM], 0.0, tl.float32)
    for i in tl.range(split, count * PAGE_SIZE // TILE, SPLITS):
        j = i * TILE + tl.arange(0, TILE)
        page = tl.load(IDS + g * count + j // PAGE_SIZE).to(tl.int32)
        token = page * PAGE_SIZE + j % PAGE_SIZE
        off = (token[:, None] * HEADS + g) * DIM + d[None, :]
        k = tl.load(K + off)
        v = tl.load(V + off).to(tl.float32)
        m0, z0, a0, _, _ = online_page(q0, k, v, m0, z0, a0)
        m1, z1, a1, _, _ = online_page(q1, k, v, m1, z1, a1)
    finish(OUT, PARTS, DONE, g, split, m0, z0, a0, m1, z1, a1, DIM, SPLITS)


class Gather(DecodeBuffers):
    def __init__(self, q, k, v, splits, warps, *, fp32=False):
        super().__init__(q, k, v, splits, warps)
        if fp32:
            self.out = torch.empty_like(q, dtype=torch.float32)
            self.args = q, k, v, self.out, self.parts, self.done

    def run(self, ids, page_size):
        count = ids.size(1)
        tokens = count * page_size
        assert ids.shape == (GROUPS, count) and ids.is_contiguous()
        assert tokens % PAGE == 0 and tokens >= PAGE * self.splits
        _gather[self.grid](
            *self.args,
            ids,
            count,
            page_size,
            self.splits,
            GROUPS,
            D,
            PAGE,
            num_warps=self.warps,
            num_stages=1,
        )
        return self.out

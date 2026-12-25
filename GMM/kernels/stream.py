"""Column-streaming GEMV and small-batch GEMM. Each token has its own order.

Each CTA accumulates a disjoint reduction slice in FP32, then the final
kernel merges slices. A start/end pair allows progressive refinement.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _columns(
    X,
    W,
    S,
    ORDER,
    PARTS,
    start,
    end,
    M: tl.constexpr,
    N: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLITS: tl.constexpr,
    PACKED: tl.constexpr,
    ORDERED: tl.constexpr,
):
    tile = tl.program_id(0)
    split = tl.program_id(1)
    row = tl.program_id(2)
    m = tile * TILE + tl.arange(0, TILE)
    first = start + split * BLOCK
    acc = tl.full([TILE], 0.0, tl.float32)
    for pos in tl.range(first, end, BLOCK * SPLITS, num_stages=2):
        j = pos + tl.arange(0, BLOCK)
        valid = j < end
        if ORDERED:
            col = tl.load(ORDER + row * N + j, valid, 0)
        else:
            col = j
        x = tl.load(X + row * N + col, valid, 0.0).to(tl.float32)
        if PACKED:
            raw = tl.load(
                W + col[:, None] * (M // 2) + m[None, :] // 2, valid[:, None], 0
            )
            q = (raw.to(tl.int32) >> ((m[None, :] % 2) * 4)) & 15
            f = tl.load(
                S + col[:, None] * (M // 64) + m[None, :] // 64, valid[:, None], 0.0
            )
            weight = tl.where(q >= 8, q - 16, q).to(tl.float32) * f.to(tl.float32)
        else:
            weight = tl.load(W + col[:, None] * M + m[None, :], valid[:, None], 0.0).to(
                tl.float32
            )
        acc += tl.sum(weight * x[:, None], 0)
    tl.store(PARTS + (row * SPLITS + split) * M + m, acc)


@triton.jit
def _merge(P, Y, M: tl.constexpr, SPLITS: tl.constexpr):
    row = tl.program_id(1)
    m = tl.program_id(0) * 128 + tl.arange(0, 128)
    r = tl.arange(0, SPLITS)
    a = tl.load(P + (row * SPLITS + r[:, None]) * M + m[None, :], m[None, :] < M, 0.0)
    tl.store(Y + row * M + m, tl.sum(a, 0), m < M)


def stream(x, columns, order, end, start=0, splits=None):
    batch, n = x.shape
    m = columns.outputs
    assert x.is_contiguous() and x.is_cuda and x.dtype == torch.float16
    assert 0 <= start < end <= n and columns.data.shape[0] == n and m % 64 == 0
    assert columns.data.device == x.device
    if order is not None:
        assert (
            order.shape == x.shape
            and order.device == x.device
            and order.is_contiguous()
        )
        assert order.dtype in (torch.int32, torch.int64)
    if splits is None:
        splits = min(32, triton.next_power_of_2(max(1, 16384 // (batch * m))))
    assert splits in (1, 2, 4, 8, 16, 32, 64)
    partial = torch.empty((batch, splits, m), device=x.device, dtype=torch.float32)
    _columns[(m // 64, splits, batch)](
        x,
        columns.data,
        columns.scales,
        order,
        partial,
        start,
        end,
        m,
        n,
        64,
        16,
        splits,
        columns.scales is not None,
        order is not None,
        num_warps=2,
    )
    if splits == 1:
        return partial[:, 0, :]
    y = torch.empty((batch, m), device=x.device, dtype=torch.float32)
    _merge[(triton.cdiv(m, 128), batch)](partial, y, m, splits)
    return y

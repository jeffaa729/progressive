"""Dense Triton attention for one FP16 decode token at 32K context.

One CTA scans its contiguous KV range in 32-token pages. The two query
heads share K and V loads. Online softmax combines exact page contributions
and the final CTA merges the partial results in the same launch.
"""

import triton
import triton.language as tl

from .._common import D, finish, online_page


@triton.jit
def _triton_dense(
    Q, K, V, OUT, PARTS, DONE, P: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr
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
    for i in tl.range(0, P):
        j = split * P + i
        off = ((j * 32 + tl.arange(0, 32))[:, None] * 8 + g) * D + d[None, :]
        k = tl.load(K + off)
        v = tl.load(V + off).to(tl.float32)
        m0, z0, a0, _, _ = online_page(q0, k, v, m0, z0, a0)
        m1, z1, a1, _, _ = online_page(q1, k, v, m1, z1, a1)
    finish(OUT, PARTS, DONE, g, split, m0, z0, a0, m1, z1, a1, D, SPLITS)


def triton_dense(buffers):
    _triton_dense[buffers.grid](
        *buffers.args,
        buffers.pages,
        D,
        buffers.splits,
        num_warps=buffers.warps,
        num_stages=1,
    )
    return buffers.out

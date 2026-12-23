"""In-house adaptive budget control for Progressive.

Use the same coarse output, ordering and eight-page increments. Predict the
stopping point from the remaining squared residual masses before reading KV.
The threshold absorbs a fixed correction scale shared by all ranges.
"""

import triton
import triton.language as tl

from .._pages import begin, publish, traverse


@triton.jit
def _adaptive(
    Q,
    K,
    V,
    OUT,
    PARTS,
    DONE,
    META,
    TMP,
    USED,
    threshold,
    P: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    g = tl.program_id(0) % 8
    split = tl.program_id(0) // 8
    ctx, state = begin(Q, META, TMP, g, split, SPLITS, P, D, False)
    w = ctx[4]
    i = tl.arange(0, P)
    u = tl.sqrt(tl.load(w + 6 * P + i)) / state[2]
    v = tl.sqrt(tl.load(w + 7 * P + i)) / state[3]
    eligible = (i > 0) & (i % 8 == 0) & (tl.maximum(u, v) <= threshold)
    count = tl.min(tl.where(eligible, i, P), 0)
    state = traverse(K, V, g, split, ctx, state, count, P, D, SPLITS, False)
    publish(OUT, PARTS, DONE, USED, g, split, state, count, D, SPLITS)


def adaptive_sparse(buffers, threshold):
    return buffers.launch(_adaptive, threshold)

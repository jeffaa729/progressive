"""Fixed-budget refinement of a coarse attention estimate.

Divide the total exact-page budget across KV ranges and refine the
highest-ranked pages. The remaining pages retain their coarse estimates.
"""

import triton
import triton.language as tl

from .._pages import begin, publish, traverse


@triton.jit
def _fixed(
    Q,
    K,
    V,
    OUT,
    PARTS,
    DONE,
    META,
    TMP,
    USED,
    LIMIT: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    g = tl.program_id(0) % 8
    split = tl.program_id(0) // 8
    ctx, state = begin(Q, META, TMP, g, split, SPLITS, P, D, False)
    limit = LIMIT // SPLITS + (split < LIMIT % SPLITS).to(tl.int32)
    state = traverse(K, V, g, split, ctx, state, limit, P, D, SPLITS, False)
    publish(OUT, PARTS, DONE, USED, g, split, state, limit, D, SPLITS)


def fixed(buffers, limit=600):
    assert buffers.splits <= limit <= buffers.splits * buffers.pages
    return buffers.launch(_fixed, limit)

"""Block-sparse attention with a fixed global page budget per KV head.

Distribute the budget across KV ranges. Rank pages by full-page key
bounds and evaluate exact softmax over just the selected positions.
"""

import triton
import triton.language as tl

from .._pages import begin, publish, traverse


@triton.jit
def _sparse(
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
    ctx, state = begin(Q, META, TMP, g, split, SPLITS, P, D, True)
    limit = LIMIT // SPLITS + (split < LIMIT % SPLITS).to(tl.int32)
    state = traverse(K, V, g, split, ctx, state, limit, P, D, SPLITS, True)
    publish(OUT, PARTS, DONE, USED, g, split, state, limit, D, SPLITS)


def sparse(buffers, limit=656):
    assert buffers.splits <= limit <= buffers.splits * buffers.pages
    return buffers.launch(_sparse, limit)

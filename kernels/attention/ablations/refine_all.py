"""Full refinement control for progressive attention.

Build the same coarse estimate and ranking, then refine every page.
The result targets dense attention and exposes the cost of decomposition.
"""

import triton
import triton.language as tl

from .._pages import begin, publish, traverse


@triton.jit
def _refine_all(
    Q,
    K,
    V,
    OUT,
    PARTS,
    DONE,
    META,
    TMP,
    USED,
    P: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    g = tl.program_id(0) % 8
    split = tl.program_id(0) // 8
    ctx, state = begin(Q, META, TMP, g, split, SPLITS, P, D, False)
    limit = tl.full([], P, tl.int32)
    state = traverse(K, V, g, split, ctx, state, limit, P, D, SPLITS, False)
    publish(OUT, PARTS, DONE, USED, g, split, state, limit, D, SPLITS)


def refine_all(buffers):
    return buffers.launch(_refine_all)

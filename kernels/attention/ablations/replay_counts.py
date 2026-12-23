"""Replay the exact page counts recorded by progressive attention.

Each CTA recomputes its ranking and processes its recorded prefix.
The benchmark compares this diagnostic with online stopping to measure
the cost of feedback at the same amount of exact KV work.
"""

import triton
import triton.language as tl

from .._pages import begin, publish, traverse


@triton.jit
def _replay_counts(
    Q,
    K,
    V,
    OUT,
    PARTS,
    DONE,
    META,
    TMP,
    USED,
    COUNTS,
    P: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    g = tl.program_id(0) % 8
    split = tl.program_id(0) // 8
    ctx, state = begin(Q, META, TMP, g, split, SPLITS, P, D, False)
    limit = tl.load(COUNTS + g * SPLITS + split)
    state = traverse(K, V, g, split, ctx, state, limit, P, D, SPLITS, False)
    publish(OUT, PARTS, DONE, USED, g, split, state, limit, D, SPLITS)


def replay_counts(buffers, counts):
    assert counts.shape == buffers.used.shape and counts.is_contiguous()
    assert counts.device == buffers.used.device and counts.dtype == buffers.used.dtype
    return buffers.launch(_replay_counts, counts)

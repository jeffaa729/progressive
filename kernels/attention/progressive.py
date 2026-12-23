"""Progressive attention with independent early stopping per KV range.

Start with a pivot and centroid estimate for every page. Replace ranked
pages with exact contributions, checking both queries every eight pages.
Stop when both estimated residuals fall below the empirical threshold.
"""

import triton
import triton.language as tl

from ._pages import begin, observe, publish, risk_scale, visit

FEEDBACK_THRESHOLD = 0.0052862823757824935


@triton.jit
def _progressive(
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
    cap,
    P: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    g = tl.program_id(0) % 8
    split = tl.program_id(0) // 8
    ctx, state = begin(Q, META, TMP, g, split, SPLITS, P, D, False)
    w = ctx[4]
    zero = tl.full([], 0.0, tl.float32)
    history = (zero, zero, zero, zero)
    i = 0
    limit = tl.minimum(cap, P)
    while i < limit:
        state, correction = visit(
            K, V, g, split, ctx, state, i, P, D, SPLITS, False, True
        )
        i += 1
        history = observe(ctx, state, correction, history, i, P)
        if i % 8 == 0:
            u0, u1 = risk_scale(ctx, state, history, i, P)
            risk0 = tl.sqrt(tl.load(w + 6 * P + i, mask=i < P, other=0.0)) * u0
            risk1 = tl.sqrt(tl.load(w + 7 * P + i, mask=i < P, other=0.0)) * u1
            limit = tl.where(tl.maximum(risk0, risk1) <= threshold, i, limit)
    publish(OUT, PARTS, DONE, USED, g, split, state, limit, D, SPLITS)


def progressive(buffers, threshold=FEEDBACK_THRESHOLD, *, cap=None):
    """Optionally bound exact refinement pages per split, including partial rounds."""
    limit = buffers.pages if cap is None else cap
    assert 1 <= limit <= buffers.pages
    return buffers.launch(_progressive, threshold, limit)

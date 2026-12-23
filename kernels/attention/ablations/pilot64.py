"""Pilot64 attention with one budget decision per KV range.

Refine 64 pages, estimate the correction size, then choose a final page
count in steps of eight. This measures the effect of deciding once.
"""

import triton
import triton.language as tl

from .._pages import begin, observe, publish, risk_scale, visit

PILOT_THRESHOLD = 0.005554309442923297


@triton.jit
def _pilot64(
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
    zero = tl.full([], 0.0, tl.float32)
    history = (zero, zero, zero, zero)
    i = 0
    limit = tl.full([], P, tl.int32)
    while i < limit:
        state, correction = visit(
            K, V, g, split, ctx, state, i, P, D, SPLITS, False, True
        )
        i += 1
        if i <= 64:
            history = observe(ctx, state, correction, history, i, P)
            if i == 64:
                u0, u1 = risk_scale(ctx, state, history, i, P)
                check = 64 + tl.arange(0, 128) * 8
                risk0 = tl.sqrt(tl.load(w + 6 * P + check, check < P, 0.0)) * u0
                risk1 = tl.sqrt(tl.load(w + 7 * P + check, check < P, 0.0)) * u1
                limit = 64 + 8 * tl.sum(
                    (tl.maximum(risk0, risk1) > threshold).to(tl.int32), 0
                )
    publish(OUT, PARTS, DONE, USED, g, split, state, limit, D, SPLITS)


def pilot64(buffers, threshold=PILOT_THRESHOLD):
    assert buffers.pages >= 64
    return buffers.launch(_pilot64, threshold)

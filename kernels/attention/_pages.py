"""Reusable page metadata and Triton helpers for ranked KV traversal.

A page stores the key farthest from its centroid, the average of the
other 31 key/value pairs and bounds on their keys. The query-dependent
ranking, prefix updates and final reduction run inside each caller's CTA.
"""

import torch
import triton
import triton.language as tl

from ._common import GROUPS, PAGE, D, DecodeBuffers, dot, finish, online_page


def build_index(k, v):
    """Build FP16 metadata once. Keep the physical KV layout shared with FA."""
    keys, values = (
        a[0].view(-1, PAGE, GROUPS, D).permute(2, 0, 1, 3).float() for a in (k, v)
    )
    center = keys.mean(2, keepdim=True).half().float()
    pivot = (keys - center).square().sum(-1).argmax(-1)
    m = torch.arange(PAGE, device=k.device) == pivot[..., None]

    def pick(x):
        return x.gather(2, pivot[..., None, None].expand(-1, -1, 1, D)).squeeze(2)

    def residual(x):
        return x.masked_fill(m[..., None], 0).sum(2) / 31

    data = [
        keys.masked_fill(m[..., None], float("inf")).amin(2),
        keys.masked_fill(m[..., None], -float("inf")).amax(2),
        pick(keys),
        pick(values),
        residual(keys),
        residual(values),
    ]
    return torch.stack(data, dim=1).half().contiguous()


@triton.jit
def _rank_and_summary(
    Q,
    META,
    TMP,
    g,
    split,
    SPLITS: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    SPARSE: tl.constexpr,
):
    d = tl.arange(0, D)
    q0 = tl.load(Q + g * 2 * D + d).to(tl.float32) * 0.08838834764831845
    q1 = tl.load(Q + (g * 2 + 1) * D + d).to(tl.float32) * 0.08838834764831845
    w = TMP + (g * SPLITS + split) * P * 10
    stride: tl.constexpr = SPLITS * P * D
    meta = META + g * 6 * stride + split * P * D
    ids = tl.arange(0, P)
    for i in tl.range(0, P, T, num_stages=1):
        j = i + tl.arange(0, T)
        ptr = meta + j[:, None] * D + d[None, :]
        lo = tl.load(ptr).to(tl.float32)
        hi = tl.load(ptr + stride).to(tl.float32)
        pk = tl.load(ptr + 2 * stride)
        if SPARSE:
            # Dropping a page also drops its pivot, so rank by the whole page.
            lo = tl.minimum(lo, pk.to(tl.float32))
            hi = tl.maximum(hi, pk.to(tl.float32))
        s0 = tl.sum(tl.where(q0[None, :] >= 0, hi, lo) * q0[None, :], 1)
        s1 = tl.sum(tl.where(q1[None, :] >= 0, hi, lo) * q1[None, :], 1)
        tl.store(w + j, tl.maximum(s0, s1))
        if not SPARSE:
            rk = tl.load(ptr + 4 * stride)
            tl.store(w + P + j, dot(pk, q0))
            tl.store(w + 2 * P + j, dot(rk, q0))
            tl.store(w + 3 * P + j, dot(pk, q1))
            tl.store(w + 4 * P + j, dot(rk, q1))
    tl.debug_barrier()
    # Encode the original id in the low bits for deterministic tie breaking.
    raw = tl.load(w + ids).to(tl.int32, bitcast=True)
    sortable = raw ^ ((raw >> 31) & 0x7FFFFFFF)
    packed = (sortable.to(tl.int64) << 16) | (P - 1 - ids).to(tl.int64)
    order = P - 1 - (tl.sort(packed, descending=True) & 65535).to(tl.int32)
    tl.store(w + 5 * P + ids, order.to(tl.float32))
    a0 = tl.full([D], 0.0, tl.float32)
    a1 = tl.full([D], 0.0, tl.float32)
    z0 = 0.0
    z1 = 0.0
    if not SPARSE:
        b0 = tl.load(w + P + ids)
        c0 = tl.load(w + 2 * P + ids)
        b1 = tl.load(w + 3 * P + ids)
        c1 = tl.load(w + 4 * P + ids)
        m0 = tl.max(tl.maximum(b0, c0), 0)
        m1 = tl.max(tl.maximum(b1, c1), 0)
        p0 = tl.exp(b0 - m0)
        r0 = 31.0 * tl.exp(c0 - m0)
        p1 = tl.exp(b1 - m1)
        r1 = 31.0 * tl.exp(c1 - m1)
        z0 = tl.sum(p0 + r0, 0)
        z1 = tl.sum(p1 + r1, 0)
        tl.store(w + P + ids, p0)
        tl.store(w + 2 * P + ids, r0)
        tl.store(w + 3 * P + ids, p1)
        tl.store(w + 4 * P + ids, r1)
        tl.debug_barrier()
        v0 = tl.load(w + 2 * P + order)
        v1 = tl.load(w + 4 * P + order)
        tl.store(w + 6 * P + ids, tl.cumsum(v0 * v0, axis=0, reverse=True))
        tl.store(w + 7 * P + ids, tl.cumsum(v1 * v1, axis=0, reverse=True))
        for i in tl.range(0, P, T, num_stages=1):
            j = i + tl.arange(0, T)
            ptr = meta + j[:, None] * D + d[None, :]
            pv = tl.load(ptr + 3 * stride).to(tl.float32)
            rv = tl.load(ptr + 5 * stride).to(tl.float32)
            a0 += tl.sum(
                pv * tl.load(w + P + j)[:, None] + rv * tl.load(w + 2 * P + j)[:, None],
                0,
            )
            a1 += tl.sum(
                pv * tl.load(w + 3 * P + j)[:, None]
                + rv * tl.load(w + 4 * P + j)[:, None],
                0,
            )
    else:
        m0 = -float("inf")
        m1 = -float("inf")
    tl.debug_barrier()
    return q0, q1, m0, m1, z0, z1, a0, a1


@triton.jit
def _page(q, k, v, m, z, a, pm, rm, pv, rv, FEEDBACK: tl.constexpr):
    new_m, new_z, new_a, dz, da = online_page(q, k, v, m, z, a)
    # Replace the coarse page in the same units as the new normalizer.
    scale = tl.exp(m - new_m)
    old_z = scale * (pm + rm)
    old_a = scale * (pm * pv + rm * rv)
    new_z -= old_z
    new_a -= old_a
    dz -= old_z
    da -= old_a
    if FEEDBACK:
        out = new_a / new_z
        err = da - out * dz
        effect = tl.sum(err * err, 0) / tl.maximum(tl.sum(out * out, 0), 1e-24)
    else:
        effect = 0.0
    return new_m, new_z, new_a, effect


@triton.jit
def begin(
    Q,
    META,
    TMP,
    g,
    split,
    SPLITS: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    SPARSE: tl.constexpr,
):
    q0, q1, m0, m1, z0, z1, a0, a1 = _rank_and_summary(
        Q, META, TMP, g, split, SPLITS, P, D, 16, SPARSE
    )
    w = TMP + (g * SPLITS + split) * P * 10
    meta = META + (g * 6 * SPLITS + split) * P * D
    return (q0, q1, m0, m1, w, meta), (m0, m1, z0, z1, a0, a1)


@triton.jit
def visit(
    K,
    V,
    g,
    split,
    ctx,
    state,
    i,
    P: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    SPARSE: tl.constexpr,
    FEEDBACK: tl.constexpr,
):
    q0, q1, start0, start1, w, meta = ctx
    m0, m1, z0, z1, a0, a1 = state
    stride: tl.constexpr = SPLITS * P * D
    d = tl.arange(0, D)
    j = tl.load(w + 5 * P + i).to(tl.int32)
    off = (((split * P + j) * 32 + tl.arange(0, 32))[:, None] * 8 + g) * D + d[None, :]
    k = tl.load(K + off)
    v = tl.load(V + off).to(tl.float32)
    if SPARSE:
        pv = tl.full([D], 0.0, tl.float32)
        rv = tl.full([D], 0.0, tl.float32)
        pm0, rm0, pm1, rm1 = 0.0, 0.0, 0.0, 0.0
    else:
        pv = tl.load(meta + 3 * stride + j * D + d).to(tl.float32)
        rv = tl.load(meta + 5 * stride + j * D + d).to(tl.float32)
        s0 = tl.exp(start0 - m0)
        s1 = tl.exp(start1 - m1)
        pm0 = tl.load(w + P + j) * s0
        rm0 = tl.load(w + 2 * P + j) * s0
        pm1 = tl.load(w + 3 * P + j) * s1
        rm1 = tl.load(w + 4 * P + j) * s1
    m0, z0, a0, err0 = _page(q0, k, v, m0, z0, a0, pm0, rm0, pv, rv, FEEDBACK)
    m1, z1, a1, err1 = _page(q1, k, v, m1, z1, a1, pm1, rm1, pv, rv, FEEDBACK)
    return (m0, m1, z0, z1, a0, a1), (j, err0, err1)


@triton.jit
def publish(
    OUT,
    PARTS,
    DONE,
    USED,
    g,
    split,
    state,
    count,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
):
    m0, m1, z0, z1, a0, a1 = state
    tl.store(USED + g * SPLITS + split, count)
    finish(OUT, PARTS, DONE, g, split, m0, z0, a0, m1, z1, a1, D, SPLITS)


@triton.jit
def traverse(
    K,
    V,
    g,
    split,
    ctx,
    state,
    count,
    P: tl.constexpr,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    SPARSE: tl.constexpr,
):
    i = 0
    while i < count:
        state, _ = visit(K, V, g, split, ctx, state, i, P, D, SPLITS, SPARSE, False)
        i += 1
    return state


@triton.jit
def observe(ctx, state, correction, history, i, P: tl.constexpr):
    """Track squared corrections and residual mass in common softmax units."""
    start0, start1, w = ctx[2], ctx[3], ctx[4]
    m0, m1 = state[0], state[1]
    j, err0, err1 = correction
    e0, e1, f0, f1 = history
    e0 += err0 * tl.exp(2.0 * (m0 - start0))
    e1 += err1 * tl.exp(2.0 * (m1 - start1))
    f0 += tl.load(w + 2 * P + j) * tl.load(w + 2 * P + j)
    f1 += tl.load(w + 4 * P + j) * tl.load(w + 4 * P + j)
    if i % 4 == 0:
        base = w + 8 * P + i
        tl.store(base, e0)
        tl.store(base + 1, e1)
        tl.store(base + 2, f0)
        tl.store(base + 3, f1)
    return e0, e1, f0, f1


@triton.jit
def risk_scale(ctx, state, history, i, P: tl.constexpr):
    """Estimate correction size over the most recent half of the prefix."""
    start0, start1, w = ctx[2], ctx[3], ctx[4]
    m0, m1, z0, z1 = state[0], state[1], state[2], state[3]
    e0, e1, f0, f1 = history
    tl.debug_barrier()
    h = w + 8 * P + i // 2
    c0 = tl.sqrt(
        tl.maximum(0.0, e0 - tl.load(h)) / tl.maximum(f0 - tl.load(h + 2), 1e-30)
    )
    c1 = tl.sqrt(
        tl.maximum(0.0, e1 - tl.load(h + 1)) / tl.maximum(f1 - tl.load(h + 3), 1e-30)
    )
    u0 = tl.minimum(100.0, tl.maximum(0.1, c0)) * tl.exp(start0 - m0) / z0
    u1 = tl.minimum(100.0, tl.maximum(0.1, c1)) * tl.exp(start1 - m1) / z1
    return u0, u1


class PageBuffers(DecodeBuffers):
    def __init__(self, q, k, v, meta, splits=8, warps=2):
        super().__init__(q, k, v, splits, warps)
        assert meta.shape == (GROUPS, 6, self.pages * splits, D)
        assert (
            meta.device == q.device and meta.is_contiguous() and meta.dtype == q.dtype
        )
        self.used = torch.empty((GROUPS, splits), device=q.device, dtype=torch.int32)
        self.tmp = torch.empty(
            (GROUPS, splits, 10, self.pages), device=q.device, dtype=torch.float32
        )
        self.refine_args = (*self.args, meta, self.tmp, self.used)

    @property
    def order(self):
        return self.tmp[:, :, 5, :].long()

    def launch(self, kernel, *params):
        kernel[self.grid](
            *self.refine_args,
            *params,
            self.pages,
            D,
            self.splits,
            num_warps=self.warps,
            num_stages=1,
        )
        return self.out

"""Quest + Twilight-style select-then-prune decode (arXiv 2502.02770).

A shared Quest shortlist feeds per-query top-p on asymmetric INT4 keys.
The default benchmark uses FTKA bounds and upstream CUDA top-p pruning.
The diagnostic path retains the original sorted reference for replay.
"""

import torch
import triton
import triton.language as tl

from .._common import GROUPS, finish
from .ftka import prune
from .quest import Quest


@triton.jit
def _score(Q, PACK, SCALE, BIAS, PAGES, SCORES, N: tl.constexpr):
    g = tl.program_id(0) % 8
    t = tl.program_id(0) // 8 * 32 + tl.arange(0, 32)
    idx = tl.load(PAGES + g * (N // 16) + t // 16).to(tl.int32) * 16 + t % 16
    row = idx * 8 + g
    d = tl.arange(0, 64)
    packed = tl.load(PACK + row[:, None] * 64 + d[None, :])
    s = tl.load(SCALE + row).to(tl.float32)
    z = tl.load(BIAS + row).to(tl.float32)
    lo = (packed & 15).to(tl.float32) * s[:, None] + z[:, None]
    hi = (packed >> 4).to(tl.float32) * s[:, None] + z[:, None]
    for h in tl.static_range(2):
        ptr = Q + (2 * g + h) * 128 + d
        a = tl.load(ptr).to(tl.float32)
        b = tl.load(ptr + 64).to(tl.float32)
        score = tl.sum(lo * a[None, :] + hi * b[None, :], 1) * 0.08838834764831845
        tl.store(SCORES + (2 * g + h) * N + t, score)


@triton.jit
def _branch(q, K, V, ids, pages, count, g, split, d, S: tl.constexpr):
    m = -float("inf")
    z = 0.0
    a = tl.full([128], 0.0, tl.float32)
    for i in tl.range(split * 32, count, 32 * S):
        t = i + tl.arange(0, 32)
        j = tl.load(ids + t, t < count, 0).to(tl.int32)
        if pages is None:
            token = j
        else:
            token = tl.load(pages + j // 16).to(tl.int32) * 16 + j % 16
        off = (token[:, None] * 8 + g) * 128 + d[None, :]
        k = tl.load(K + off, (t < count)[:, None], 0.0).to(tl.float32)
        v = tl.load(V + off, (t < count)[:, None], 0.0).to(tl.float32)
        scores = tl.where(t < count, tl.sum(q[None, :] * k, 1), -float("inf"))
        new = tl.maximum(m, tl.max(scores, 0))
        w = tl.exp(scores - new)
        a = a * tl.exp(m - new) + tl.sum(w[:, None] * v, 0)
        z = z * tl.exp(m - new) + tl.sum(w, 0)
        m = new
    return m, z, a


@triton.jit
def _ragged(
    Q, K, V, OUT, PARTS, DONE, IDS, PAGES, COUNTS, N: tl.constexpr, S: tl.constexpr
):
    g = tl.program_id(0) % 8
    split = tl.program_id(0) // 8
    d = tl.arange(0, 128)
    q = Q + g * 256 + d
    if PAGES is None:
        pages = None
    else:
        pages = PAGES + g * (N // 16)
    ids = IDS + 2 * g * N
    c = COUNTS + 2 * g
    a = tl.load(q).to(tl.float32) * 0.08838834764831845
    b = tl.load(q + 128).to(tl.float32) * 0.08838834764831845
    m0, z0, y0 = _branch(a, K, V, ids, pages, tl.load(c), g, split, d, S)
    m1, z1, y1 = _branch(b, K, V, ids + N, pages, tl.load(c + 1), g, split, d, S)
    finish(OUT, PARTS, DONE, g, split, m0, z0, y0, m1, z1, y1, 128, S)


class Twilight(Quest):
    def __init__(self, q, k, v, splits=8, warps=2, *, selector=None):
        super().__init__(q, k, v, splits, warps)
        self.selector = selector
        self.bias = k.amin(-1)
        self.scale = ((k.amax(-1) - self.bias) / 15).clamp_min(1e-6)
        quant = (
            ((k - self.bias[..., None]) / self.scale[..., None])
            .round()
            .clamp(0, 15)
            .byte()
        )
        self.pack = (quant[..., :64] | (quant[..., 64:] << 4)).contiguous()

    def select_tokens(self, tokens, p):
        pages = (self.selector or self).select(tokens)
        scores = torch.empty(
            (GROUPS, 2, tokens), device=self.q.device, dtype=torch.float32
        )
        _score[(GROUPS * tokens // 32,)](
            self.q, self.pack, self.scale, self.bias, pages, scores, tokens, num_warps=2
        )
        if self.selector is not None:
            ids, counts = prune(self.selector.ops, scores, p)
            return pages, ids, counts
        sorted_scores, ids = scores.sort(dim=-1, descending=True)
        cdf = sorted_scores.softmax(-1).cumsum(-1)
        counts = ((cdf < p).sum(-1, dtype=torch.int32) + 1).clamp_max(tokens)
        return pages, ids, counts

    def __call__(self, tokens, p):
        pages, ids, self.counts = self.select_tokens(tokens, p)
        b = self.gather
        _ragged[b.grid](
            *b.args,
            ids,
            pages,
            self.counts,
            tokens,
            b.splits,
            num_warps=b.warps,
            num_stages=1,
        )
        return b.out

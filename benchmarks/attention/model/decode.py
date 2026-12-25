"""Prepare the frozen prefix, run sparse attention and merge the recent suffix."""

import torch

from benchmarks.attention.model.settings import ARMS, CHUNK
from kernels.attention._pages import PageBuffers, build_index
from kernels.attention.progressive import progressive
from kernels.attention.sparse.quest import Quest
from kernels.attention.sparse.sparq import SparQ


def index_prompt(cache, cut):
    """Build the frozen prefix index one layer at a time for host-streamed replay."""
    return [
        build_index(k[None, :cut].cuda(), v[None, :cut].cuda()).cpu() for k, v in cache
    ]


def prepare(q, base, method, meta=None, transpose=True):
    k, v = base
    args = (q, k[None], v[None])
    splits = len(k) // CHUNK
    if method == "Progressive":
        if meta is None:
            meta = build_index(k[None], v[None])
        return PageBuffers(*args, meta, splits)
    if method == "Quest":
        return Quest(*args, splits)
    return SparQ(*args, splits, transpose=transpose)


def sparse(op, q, arm):
    """Update partial softmax states. Blend mean V into SparQ's prefix numerator."""
    name, setting, r = ARMS[arm]
    if name == "Progressive":
        op.args[0].copy_(q)
        progressive(op, setting)
        return op.parts
    g = op.gather
    g.args[0].copy_(q)
    n = g.args[1].size(1)
    budget = round(n * setting / 32) * 32
    if name == "Quest":
        op(budget)
    else:
        ids, prob = op.select(budget, r)
        g.run(ids, 1)
        mass = prob.gather(2, ids[:, None].expand(-1, 2, -1)).sum(-1, True)
        s = g.splits
        _, z, a = g.parts.view(8, 2, -1).split([s, s, 128 * s], -1)
        a = a.view(8, 2, s, 128)
        a.lerp_(op.mean_v[:, :, None, :] * z[..., None], 1 - mass[..., None])
    return g.parts


def merge(q, k, v, parts, splits, mask=None):
    """Combine exact recent KV with each partial numerator and partition sum."""
    logits = q.view(8, 2, 128).float() @ k.transpose(0, 1).float().mT / 128**0.5
    if mask is not None:
        logits = logits.masked_fill(mask, -torch.inf)
    x = parts.view(8, 2, -1)
    m, z, a = x.split([splits, splits, 128 * splits], -1)
    peak = torch.maximum(logits.amax(-1, True), m.amax(-1, True))
    s = (m - peak).exp()
    p = (logits - peak).exp()
    num = (a.view(8, 2, splits, 128) * s[..., None]).sum(2) + p @ v.transpose(
        0, 1
    ).float()
    return (num / ((s * z).sum(2, True) + p.sum(2, True))).half().view_as(q)

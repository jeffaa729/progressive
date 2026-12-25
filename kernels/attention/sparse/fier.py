"""FIER retrieval for 32K GQA, adapted from SimWangArizona/FIER evaluation/fier_attention.py.

Keep one bit per key coordinate with per-channel min/max over 32 tokens.
The local packed selector uses FP32 accumulation and the reference width-5
average pool. Each query head gathers its own original FP16 tokens.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .._common import DecodeBuffers
from .twilight import _ragged


@triton.jit
def _score(Q, BITS, LO, HI, OUT, N: tl.constexpr):
    group = tl.program_id(0)
    g = group // (N // 32)
    tile = group % (N // 32)
    t = tl.arange(0, 32)
    d = tl.arange(0, 128)
    ptr = group * 128 + d
    bits = tl.load(BITS + ptr).to(tl.uint32)
    lo = tl.load(LO + ptr).to(tl.float32)
    hi = tl.load(HI + ptr).to(tl.float32)
    bit = (bits[None, :] >> t[:, None].to(tl.uint32)) & 1
    key = tl.where(bit != 0, hi[None, :], lo[None, :])
    for h in tl.static_range(2):
        query = tl.load(Q + (2 * g + h) * 128 + d).to(tl.float32)
        score = tl.sum(query[None, :] * key, 1) * 0.08838834764831845
        tl.store(OUT + (2 * g + h) * N + tile * 32 + t, score)


class FIER(DecodeBuffers):
    def __init__(self, q, k, v):
        super().__init__(q, k, v, 8, 2)
        self.length = k.shape[1]
        assert self.length % 32 == 0
        groups = k[0].transpose(0, 1).reshape(8, -1, 32, 128)
        self.lo, self.hi = torch.aminmax(groups, dim=2)
        midpoint = (self.lo.float() + self.hi.float()) * 0.5
        bits = (groups > midpoint.unsqueeze(2)).int()
        shift = torch.arange(32, device=k.device, dtype=torch.int32)
        self.bits = (bits << shift[:, None]).sum(2, dtype=torch.int32)

    def scores(self):
        scores = torch.empty(
            (1, 16, self.length), device=self.bits.device, dtype=torch.float32
        )
        _score[(8 * self.length // 32,)](
            self.args[0], self.bits, self.lo, self.hi, scores, self.length, num_warps=4
        )
        return F.avg_pool1d(scores, 5, stride=1, padding=2)

    def __call__(self, tokens):
        assert 0 < tokens <= self.length
        ids = self.scores().topk(tokens, sorted=False).indices
        counts = torch.full((16,), tokens, device=ids.device, dtype=torch.int32)
        _ragged[self.grid](
            *self.args,
            ids,
            None,
            counts,
            tokens,
            self.splits,
            num_warps=self.warps,
            num_stages=1,
        )
        return self.out

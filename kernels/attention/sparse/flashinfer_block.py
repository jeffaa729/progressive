"""FlashInfer block-sparse decode with online FTKA page selection.

Each KV group is a separate BSR row with two query heads. The 16-token
Quest path ranks globally. The 32-token control reserves equal quotas
for eight contiguous ranges, matching the original Block Sparse control.
"""

import torch
from flashinfer.sparse import BlockSparseAttentionWrapper


class BlockDecode:
    def __init__(self, selector, k, v, workspace, tokens, ranges):
        q = selector.q
        page = selector.page
        assert tokens % (ranges * page) == 0
        self.selector = selector
        self.ranges = ranges
        self.quota = tokens // (ranges * page)
        self.q = q.view(8, 2, 128)
        self.k, self.v = k, v
        count = tokens // page
        opts = dict(device=q.device, dtype=torch.int32)
        self.indices = torch.zeros(8 * count, **opts)
        self.offset = torch.arange(8 * ranges, **opts).view(8, ranges, 1)
        self.offset *= k.size(0) // (page * 8 * ranges)
        self.op = BlockSparseAttentionWrapper(workspace, backend="fa2")
        self.op.plan(
            torch.arange(9, **opts) * count,
            self.indices,
            8,
            k.size(0),
            1,
            page,
            2,
            1,
            128,
            q_data_type=q.dtype,
        )

    def __call__(self):
        scores = self.selector.bounds().amax(1).view(8, self.ranges, -1)
        ids = scores.topk(self.quota, sorted=False).indices
        self.indices.view_as(ids).copy_(ids + self.offset)
        return self.op.run(self.q, self.k, self.v).view_as(self.selector.q)

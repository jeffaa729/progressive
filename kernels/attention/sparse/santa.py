"""S²ANTA-Prop. Upstream systematic CUDA sampler with proportional tile budgets.

Count distinct V rows per GQA group in a separate diagnostic call.
The timed call includes the complete K pass, tile allocation and V sampling.
"""

import sys
from importlib import import_module


class SantaProp:
    def __init__(self, path, q, k, v):
        sys.path.insert(0, str(path / "santa_fused_proportional_tile_budgets"))
        self.decode = import_module("santa_prop_batch_cuda").decode_systematic_batched
        self.q, self.k, self.v = q[:, 0], k, v

    def forward(self, samples, seed, counts):
        return self.decode(
            self.q, self.k, self.v, samples, seed, 0, counts, self.k.size(1)
        )

    def __call__(self, samples, seed):
        return self.forward(samples, seed, False)[0].unsqueeze(1)

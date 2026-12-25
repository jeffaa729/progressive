"""Regression cases for ties, tails, quantization and independent per-token orders."""

import unittest

import torch

from GMM.baselines.reference import reference
from GMM.kernels.layout import Columns
from GMM.kernels.selection import Selector
from GMM.kernels.stream import stream


class ColumnsTest(unittest.TestCase):
    def test_mask_and_layout(self):
        torch.manual_seed(19)
        torch.set_float32_matmul_precision("highest")
        for n in (141, 2048, 2560, 4096, 6144, 9728, 14336):
            x = torch.randn(4, n, device="cuda", dtype=torch.float16)
            x[1] = 0
            w = torch.randn(192, n, device="cuda", dtype=torch.float16)
            selector = Selector.calibrate(w, x)
            order = selector.select(x)
            self.assertTrue(
                (order.sort(1).values == torch.arange(n, device="cuda")).all()
            )
            scores = selector.scores(x).gather(1, order.long())
            band = (scores[..., None] < selector.cuts).sum(-1)
            self.assertTrue((band.diff(dim=1) >= 0).all())
            for bits in (4, 16):
                cols = Columns.pack(w, bits)
                decoded = cols.unpack()
                for k in (n // 3, n):
                    got = stream(x, cols, order, k)
                    ref = reference(x, decoded, order, k)
                    torch.testing.assert_close(got, ref, rtol=1e-4, atol=0.001)
                split = n // 3
                y = stream(x, cols, order, split) + stream(
                    x, cols, order, n, start=split
                )
                torch.testing.assert_close(y, ref, rtol=1e-4, atol=0.001)


if __name__ == "__main__":
    unittest.main()

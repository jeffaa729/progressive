"""Prefix, graph replay, full recovery, and additive compensation checks."""

import unittest

import torch
import torch.nn.functional as F

from GMM.baselines.reference import reference
from GMM.kernels.budget import PrefixGraphs
from GMM.kernels.layout import Columns
from GMM.kernels.refinement import compensate, fit_rotation, rotate
from GMM.kernels.selection import Selector


class PrefixTest(unittest.TestCase):
    def test_graph_prefix_and_reset(self):
        torch.manual_seed(88)
        w = torch.randn(128, 256, device="cuda", dtype=torch.float16)
        x = torch.randn(1, 256, device="cuda", dtype=torch.float16)
        selector = Selector.calibrate(w, x)
        packed = Columns.pack(w)
        graph = PrefixGraphs(x, packed, selector)
        for k in (64, 256, 128):
            x.normal_()
            estimates = [0.0 if j < k // 64 else float("inf") for j in range(4)]
            y, end, _ = graph.evaluate(1.0e8, estimates)
            self.assertEqual(end, k)
            expected = reference(x, w, selector.select(x), end)
            torch.testing.assert_close(y, expected, rtol=1.0e-4, atol=0.001)

    def test_orthogonal_and_tail(self):
        torch.manual_seed(42)
        w = torch.randn(64, 128, device="cuda", dtype=torch.float16)
        x = torch.randn(8, 128, device="cuda", dtype=torch.float16)
        basis = fit_rotation(x)
        exact = F.linear(x.float(), w.float())
        rotated = F.linear(rotate(x, basis).float(), rotate(w, basis).float())
        self.assertLess(float((rotated - exact).norm() / exact.norm()), 0.001)
        order = Selector.calibrate(w, x).select(x)
        identity = torch.eye(128, device="cuda", dtype=torch.float16)
        reconstructed = reference(x, w, order, 64) + compensate(
            x, order, 64, (w, identity)
        )
        self.assertLess(float((reconstructed - exact).norm() / exact.norm()), 0.001)

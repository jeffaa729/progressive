"""Small checks for benchmark selection and the shared online-softmax merge."""

import unittest
from unittest.mock import patch

import torch

from benchmarks.attention import compare
from benchmarks.attention.model.decode import merge
from benchmarks.attention.screen import match_caps
from kernels.attention.sparse.fier import FIER


class AttentionTests(unittest.TestCase):
    def test_paper_controls_run_separately(self):
        with patch.object(compare, "run") as run:
            compare.main(["--papers"])
            run.assert_called_once_with("diagnostics.paper_controls")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA test")
    def test_packed_fier_selector_and_independent_heads(self):
        gen = torch.Generator(device="cuda").manual_seed(159)
        q = torch.randn(
            1, 1, 16, 128, device="cuda", dtype=torch.float16, generator=gen
        )
        k, v = torch.randn(
            2, 1, 4096, 8, 128, device="cuda", dtype=torch.float16, generator=gen
        )
        k[:, :32, :, 0] = 3
        op = FIER(q, k, v)
        keys = k[0].transpose(0, 1).float().reshape(8, -1, 32, 128)
        low, high = torch.aminmax(keys, dim=2, keepdim=True)
        approx = torch.where(keys > (low + high) * 0.5, high, low).flatten(1, 2)
        query = q.reshape(8, 2, 128).float()
        scores = (query @ approx.mT) / 128**0.5
        ref = torch.nn.functional.avg_pool1d(
            scores.reshape(1, 16, -1), 5, stride=1, padding=2
        )
        torch.testing.assert_close(op.scores(), ref, rtol=1e-4, atol=1e-5)
        for n in (257, 4096):
            ids = op.scores().view(8, 2, -1).topk(n, sorted=False).indices
            mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(2, ids, True)
            exact = query @ keys.flatten(1, 2).mT / 128**0.5
            p = exact.masked_fill(~mask, -torch.inf).softmax(-1)
            out = p @ v[0].transpose(0, 1).float()
            torch.testing.assert_close(
                op(n).float(), out.reshape_as(q), rtol=1e-3, atol=1e-4
            )

    def test_default_runs_one_kernel_screen(self):
        with (
            patch.object(compare, "run") as run,
            patch.object(compare, "publish_screen") as publish,
            patch.object(compare, "publish") as study,
        ):
            compare.main([])
            run.assert_called_once_with("screen")
            publish.assert_called_once_with()
            self.assertEqual(study.call_count, 0)

    def test_matching_uses_fastest_eligible_median(self):
        rows = {
            "0": dict(name="FA2", relative_l2_pct=0.01, median_us=600),
            "1": dict(name="ART", relative_l2_pct=5.0, median_us=480),
            "2": dict(name="ART", relative_l2_pct=3.0, median_us=510),
            "3": dict(name="ART", relative_l2_pct=5.01, median_us=300),
        }
        result = match_caps(rows, ["FA2", "ART"], [1, 5])
        self.assertEqual(
            result, [[1, {"FA2": "0", "ART": None}], [5, {"FA2": "0", "ART": "1"}]]
        )

    def test_prefix_and_tail_match_dense(self):
        rng = torch.Generator().manual_seed(42)
        q = torch.randn(1, 1, 16, 128, generator=rng)
        k, v = torch.randn(2, 32, 8, 128, generator=rng)
        logits = q.view(8, 2, 128) @ k.transpose(0, 1).mT / 128**0.5

        # Pack two independent 8-token softmax states per query head.
        prefix = logits[..., :16].reshape(8, 2, 2, 8)
        m = prefix.amax(-1)
        p = (prefix - m[..., None]).exp()
        a = torch.einsum("ghst,stgd->ghsd", p, v[:16].view(2, 8, 8, 128))
        parts = torch.cat([m, p.sum(-1), a.flatten(2)], -1)
        for length in (1, 5, 16):
            with self.subTest(length=length):
                end = 16 + length
                ref = logits[..., :end].softmax(-1) @ v[:end].transpose(0, 1)
                mask = torch.arange(16) >= length
                masked = merge(q, k[16:], v[16:], parts, 2, mask)
                sliced = merge(q, k[16:end], v[16:end], parts, 2)
                for result in (masked, sliced):
                    torch.testing.assert_close(
                        result.float(), ref.view_as(q), rtol=0.001, atol=0.0001
                    )

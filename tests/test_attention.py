"""Small checks for benchmark selection and the shared online-softmax merge."""

import unittest
from unittest.mock import patch

import torch

from benchmarks.attention import compare
from benchmarks.attention.model.decode import merge


class AttentionTests(unittest.TestCase):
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

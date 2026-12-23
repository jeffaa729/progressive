"""PyTorch Flash SDPA reference for single-token GQA decode.

Prepare [B, H, S, D] views once and return [B, 1, H, D] after attention.
The benchmark selects SDPBackend.FLASH_ATTENTION around the timing loop.
"""

from torch.nn.functional import scaled_dot_product_attention


def torch_flash(q, k, v):
    inputs = [x.transpose(1, 2) for x in (q, k, v)]

    def forward():
        return scaled_dot_product_attention(*inputs, enable_gqa=True).transpose(1, 2)

    return forward

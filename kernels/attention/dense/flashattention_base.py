"""FlashAttention-2 reference for dense single-token GQA decode.

The external extension reads the existing FP16 KV cache in [B, S, H, D]
layout. Every cached position is visible to the query. The extension
selects the Split-KV configuration.
"""

from functools import partial

from flash_attn import flash_attn_with_kvcache


def flashattention_base(q, k, v):
    """Bind the input tensors once and return the timed forward call."""
    return partial(flash_attn_with_kvcache, q, k, v)

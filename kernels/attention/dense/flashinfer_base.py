"""Dense FlashInfer single-request NHD decode on the existing GQA cache."""

from flashinfer.decode import single_decode_with_kv_cache


def flashinfer_base(q, k, v):
    def forward():
        return single_decode_with_kv_cache(
            q[0, 0], k[0], v[0], kv_layout="NHD"
        ).view_as(q)

    return forward

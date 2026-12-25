"""Column-contiguous FP16 and signed INT4, one FP16 scale per 64 outputs."""

from dataclasses import dataclass

import torch


@dataclass
class Columns:
    data: torch.Tensor
    scales: torch.Tensor | None
    outputs: int

    @classmethod
    def pack(cls, w, bits=16):
        m, n = w.shape
        assert (
            w.is_cuda and w.dtype == torch.float16 and m % 64 == 0 and bits in (4, 16)
        )
        transposed = w.T.contiguous()
        if bits == 16:
            return cls(transposed, None, m)
        blocks = transposed.view(n, m // 64, 64).float()
        scale = (blocks.abs().amax(2) / 7).clamp_min(2**-24).half()
        q = (blocks / scale[..., None]).round().clamp(-7, 7).to(torch.int8).view(n, m)
        packed = ((q[:, 0::2] & 15) | ((q[:, 1::2] & 15) << 4)).to(torch.uint8)
        return cls(packed.contiguous(), scale.contiguous(), m)

    def unpack(self):
        if self.scales is None:
            return self.data.T
        lo = self.data & 15
        hi = self.data >> 4
        q = torch.stack((lo, hi), dim=-1).flatten(1).float()
        q = torch.where(q >= 8, q - 16, q)
        return (q * self.scales.repeat_interleave(64, dim=1)).T

    @property
    def column_bytes(self):
        return (
            self.outputs * 2
            if self.scales is None
            else self.outputs // 2 + 2 * (self.outputs // 64)
        )

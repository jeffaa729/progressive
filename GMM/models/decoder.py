"""One Qwen3 decode step with a fixed-size KV buffer and selectable linear projections."""

import torch
import torch.nn.functional as F

from ..kernels.layout import Columns
from ..kernels.selection import Selector
from ..kernels.stream import stream
from .qwen import OPS, Checkpoint


def rms(x, w):
    return F.rms_norm(x, (w.numel(),), w, eps=1e-6)


def rotate(x, w, cs):
    x = rms(x.view(1, -1, 128), w)
    left, right = x.chunk(2, -1)
    return x * cs[0] + torch.cat((-right, left), -1) * cs[1]


class Projection:
    def __init__(self, w, calibration, pct):
        self.keep = w.size(1) * pct // 100
        if self.keep:
            self.cols = Columns.pack(w)
            self.selector = Selector.calibrate(w, calibration)
        else:
            self.weight = w

    def __call__(self, x):
        if self.keep:
            ids = self.selector.select(x)
            return stream(x, self.cols, ids, self.keep).half()
        return F.linear(x, self.weight)


class Block:
    def __init__(self, net, i, policy, length):
        def weight(name):
            return net.get(f"layers.{i}.{name}")

        self.pre = weight("input_layernorm")
        self.post = weight("post_attention_layernorm")
        self.qn = weight("self_attn.q_norm")
        self.kn = weight("self_attn.k_norm")
        a = net.activations(i)
        self.proj = {
            name: Projection(net.projection(i, name), a[slot][:64], policy.get(name, 0))
            for name, (_, slot) in OPS.items()
        }
        self.keys = torch.zeros((length, 8, 128), device="cuda", dtype=torch.float16)
        self.values = torch.zeros_like(self.keys)

    def __call__(self, x, pos, mask, cs):
        p = self.proj
        z = rms(x, self.pre)
        q = rotate(p["Q"](z), self.qn, cs)
        k = rotate(p["K"](z), self.kn, cs)
        v = p["V"](z).view(1, 8, 128)
        self.keys.index_copy_(0, pos, k)
        self.values.index_copy_(0, pos, v)
        o = F.scaled_dot_product_attention(
            q.transpose(0, 1)[None],
            self.keys.transpose(0, 1)[None],
            self.values.transpose(0, 1)[None],
            attn_mask=mask,
            enable_gqa=True,
        )
        x = x + p["O"](o.reshape(1, -1).contiguous())
        h = rms(x, self.post)
        return x + p["Down"](F.silu(p["Gate"](h)) * p["Up"](h))


class Decoder:
    def __init__(self, policy, length):
        net = Checkpoint("1.7B")
        assert net.config["tie_word_embeddings"]
        self.embedding = net.get("embed_tokens")
        self.norm = net.get("norm")
        self.blocks = [Block(net, i, policy, length) for i in range(net.layers)]
        self.pos = torch.zeros(1, device="cuda", dtype=torch.long)
        self.index = torch.arange(length, device="cuda")
        freq = net.config["rope_theta"] ** (
            -torch.arange(0, 128, 2, device="cuda").float() / 128
        )
        angle = torch.outer(self.index.float(), freq).repeat(1, 2)
        self.tables = (angle.cos().half(), angle.sin().half())

    def next_logits(self, ids):
        x = self.embedding.index_select(0, ids.index_select(0, self.pos))
        cs = tuple(t.index_select(0, self.pos) for t in self.tables)
        mask = (self.index <= self.pos).view(1, 1, 1, -1)
        for block in self.blocks:
            x = block(x, self.pos, mask, cs)
        self.pos.add_(1)
        return F.linear(rms(x, self.norm), self.embedding)

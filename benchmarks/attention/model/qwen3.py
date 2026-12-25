"""Qwen3-1.7B weights, projections, feed-forward layers and dense prefill."""

import json

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def model(path):
    cfg = json.loads((path / "config.json").read_text())
    assert (
        cfg["num_hidden_layers"] == 28
        and cfg["hidden_size"] == 2048
        and cfg["tie_word_embeddings"]
    )
    weights = {}
    for file in sorted(path.glob("*.safetensors")):
        with file.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            desc = json.loads(f.read(n))
        raw = torch.from_file(str(file), size=file.stat().st_size, dtype=torch.uint8)
        for key, item in desc.items():
            if key == "__metadata__":
                continue
            a, b = item["data_offsets"]
            dtype = {
                "BF16": torch.bfloat16,
                "F32": torch.float32,
                "F16": torch.float16,
            }[item["dtype"]]
            weights[key] = raw[8 + n + a : 8 + n + b].view(dtype).view(item["shape"])
    assert torch.equal(weights["lm_head.weight"], weights["model.embed_tokens.weight"])

    def get(key):
        return weights["model." + key + ".weight"].to("cuda", torch.float16)

    layers = [
        [
            get(f"layers.{i}." + key)
            for key in (
                "input_layernorm",
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.q_norm",
                "self_attn.k_norm",
                "self_attn.o_proj",
                "post_attention_layernorm",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            )
        ]
        for i in range(28)
    ]
    angle = torch.outer(
        torch.arange(40960, device="cuda").float(),
        cfg["rope_theta"] ** (-torch.arange(0, 128, 2, device="cuda").float() / 128),
    ).repeat(1, 2)
    return (
        layers,
        get("embed_tokens"),
        get("norm"),
        (angle.cos().half()[:, None, :], angle.sin().half()[:, None, :]),
    )


def rms(x, w):
    return F.rms_norm(x.float(), (x.size(-1),), eps=1e-6).half() * w


def project(x, w, pos, tables):
    co, si = tables

    def rotate(y, norm):
        a = rms(y.view(len(x), -1, 128), norm)
        left, right = a.chunk(2, -1)
        return a * co[pos] + torch.cat((-right, left), -1) * si[pos]

    a = rms(x, w[0])
    return (
        rotate(F.linear(a, w[1]), w[4]),
        rotate(F.linear(a, w[2]), w[5]),
        F.linear(a, w[3]).view(-1, 8, 128),
    )


def finish(x, y, w):
    x = x + F.linear(y.reshape(len(x), 2048), w[6])
    for z in x.split(1024):
        a = rms(z, w[7])
        z.add_(F.linear(F.silu(F.linear(a, w[8])) * F.linear(a, w[9]), w[10]))
    return x


def prefill(net, ids):
    layers, emb, norm, tables = net
    x = emb[torch.tensor(ids, device="cuda")]
    cache = []
    for w in layers:
        q, k, v = project(x, w, slice(0, len(ids)), tables)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            y = F.scaled_dot_product_attention(
                q.transpose(0, 1)[None],
                k.transpose(0, 1)[None],
                v.transpose(0, 1)[None],
                is_causal=True,
                enable_gqa=True,
            ).transpose(1, 2)
        cache.append(torch.stack([k, v]).cpu())
        x = finish(x, y, w)
    first = int(F.linear(rms(x[-1], norm), emb).argmax())
    return cache, first

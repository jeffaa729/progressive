"""Load Qwen3 checkpoint shards lazily and pair projections with cached inputs."""

import json
from pathlib import Path

import torch

HOME = Path.home()
WEIGHTS = HOME / "pgemv17"
INPUTS = HOME / "prog-study"
OPS = {
    "Q": ("self_attn.q_proj", 0),
    "K": ("self_attn.k_proj", 0),
    "V": ("self_attn.v_proj", 0),
    "O": ("self_attn.o_proj", 1),
    "Gate": ("mlp.gate_proj", 2),
    "Up": ("mlp.up_proj", 2),
    "Down": ("mlp.down_proj", 3),
}


class Checkpoint:
    def __init__(self, size):
        self.size = size
        self.path = WEIGHTS / ("Qwen3-" + size)
        self.config = json.loads((self.path / "config.json").read_text())
        self.layers = self.config["num_hidden_layers"]
        self.state = {}
        for file in sorted(self.path.glob("*.safetensors")):
            with file.open("rb") as f:
                length = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(length))
            raw = torch.from_file(
                str(file), size=file.stat().st_size, dtype=torch.uint8
            )
            for name, desc in header.items():
                if name == "__metadata__":
                    continue
                a, b = desc["data_offsets"]
                dtype = {
                    "BF16": torch.bfloat16,
                    "F16": torch.float16,
                    "F32": torch.float32,
                }[desc["dtype"]]
                self.state[name] = (
                    raw[8 + length + a : 8 + length + b].view(dtype).view(desc["shape"])
                )

    def get(self, name):
        return self.state["model." + name + ".weight"].to("cuda", torch.float16)

    def projection(self, layer, op):
        return self.get(f"layers.{layer}.{OPS[op][0]}")

    def activations(self, layer):
        path = INPUTS / ("columns-" + self.size) / f"{layer}.pt"
        return torch.load(path, weights_only=True, map_location="cuda")

    def case(self, layer, op):
        x = self.activations(layer)[OPS[op][1]]
        # 8 calibration sequences x 8 positions. Remaining 8 sequences and 32K are held out.
        return self.projection(layer, op), x[:64], x[64:]

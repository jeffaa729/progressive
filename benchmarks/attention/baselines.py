"""Source-pinned adapters for the single-query decode benchmark."""

import importlib
import subprocess
import sys
from functools import partial

import torch

from benchmarks.attention.config import DATA, LAB
from kernels.attention.sparse.art import ART
from kernels.attention.sparse.fier import FIER
from kernels.attention.sparse.flashinfer_block import BlockDecode
from kernels.attention.sparse.ftka import PageSelector, load_ops
from kernels.attention.sparse.santa import SantaProp
from kernels.attention.sparse.twilight import Twilight

UP = DATA / "upstream"
PINS = {
    "SANTA": "48bdde71bbec3c598c58cd01c23d560889a80fef",
    "Twilight": "ee9b1c42e2f770cde7b3e028260dc6876d2dccda",
    "Twilight/flash-topk-attention": "d8803b29961c44d77a747636ad4282bd7a9094af",
    "sparq-gpt-fast": "f2eeb9d10e79d3ffecc48015e55157bab0f6e269",
}
SOURCES = {
    "S²ANTA-Prop": "OPUSLab CUDA · 完整讀 K，V 比例為各 GQA 組所選聯集，誤差取五個種子平均",
    "FIER": "移植 evaluation/fier_attention.py · 1-bit K，32 tokens / group，逐頭選取",
    "FA2": "FlashAttention 2",
    "Progressive": "Triton · 本地",
    "Quest": "FTKA + FlashInfer · 16 tokens / page，GQA 共用選頁",
    "Block Sparse": "FlashInfer BSR · FTKA 選頁，8 區各取固定配額，32 tokens / page",
    "Twilight": "FTKA + Twilight CUDA Top-p · 本地 INT4 計分與變長聚合",
    "ART": "論文適配 · 本地 Triton",
    "SparQ": "Graphcore sparq_attn · PyTorch",
}


def sparq_forward(q, k, v):
    """Prepare both K layouts and the mean V once, as in the upstream double cache."""
    sys.path.insert(0, str(UP / "sparq-gpt-fast"))
    sparq = importlib.import_module("sparq")
    query = q.view(8, 2, 1, 128)
    keys, values = (a[0].transpose(0, 1)[:, None] for a in (k, v))
    kt = keys.mT.contiguous().mT
    mean = values.mean(-2, keepdim=True, dtype=torch.float32).half()
    mask = torch.ones((1, 1, 1, k.size(1)), device=q.device, dtype=torch.bool)
    args = [a.expand(-1, 2, -1, -1) for a in (kt, keys, values)]
    cfg = sparq.SparQArgs()

    def run(tokens, channels):
        return sparq.sparq_attn(
            query, *args, mean, mask, channels, tokens, cfg
        ).reshape_as(q)

    return run


def add_baselines(q, k, v, add):
    """Plan constant shapes once. Selection and pruning run inside each timed call."""
    for repo, pin in PINS.items():
        path = UP / repo
        if not path.is_dir():
            raise FileNotFoundError(f"Expected {repo} at {path} (revision {pin})")
        actual = subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
        if actual != pin:
            raise ValueError(f"{repo}: expected {pin}, found {actual}")
    ops = load_ops(UP / "Twilight", LAB / "build")
    santa = SantaProp(UP / "SANTA", q, k, v)
    for n in (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384):
        add("S²ANTA-Prop", n, partial(santa, n, 42), usage=santa)
    fier = FIER(q, k, v)
    for n in (256, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768):
        add("FIER", n, partial(fier, n), n)
    workspace = torch.empty(16 * 1024**2, device=q.device, dtype=torch.uint8)
    flat = [a[0].transpose(0, 1).contiguous().view(-1, 1, 128) for a in (k, v)]
    selector = PageSelector(ops, q, k, 16)
    blocks = PageSelector(ops, q, k, 32)
    for n in (
        256,
        512,
        1024,
        1536,
        2048,
        3072,
        4096,
        5120,
        6144,
        7168,
        8192,
        10240,
        12288,
        16384,
        24576,
        25696,
        32768,
    ):
        run = BlockDecode(selector, *flat, workspace, n, 1)
        add("Quest", [n, 0], run, n)
    for pages in (
        16,
        32,
        48,
        64,
        96,
        128,
        160,
        192,
        224,
        256,
        320,
        384,
        448,
        512,
        576,
        656,
        704,
        768,
        896,
        1024,
    ):
        n = pages * 32
        run = BlockDecode(blocks, *flat, workspace, n, 8)
        add("Block Sparse", n, run, n)
    sparq = sparq_forward(q, k, v)
    for n in (256, 512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 12288, 16384):
        for r in (16, 32):
            add("SparQ", [n, r], partial(sparq, n, r), n, r)
    art = ART(q, k, v)
    for t in (
        0.0,
        0.0028,
        0.006,
        0.01,
        0.016,
        0.03,
        0.05,
        0.065,
        0.08,
        0.10,
        0.12,
        0.15,
        0.20,
        0.25,
        0.35,
        0.45,
        0.55,
        0.65,
        1.0,
    ):
        add("ART", t, partial(art, t), usage=art)
    twilight = Twilight(q, k, v, selector=selector)
    for n in (1024, 2048, 4096, 6144, 8192, 12288, 16384, 24576, 32768):
        for p in (0.75, 0.85, 0.9, 0.95, 0.98, 0.995):
            add("Twilight", [n, p], partial(twilight, n, p), usage=twilight)

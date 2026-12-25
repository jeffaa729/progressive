"""Pinned, single-token Down adapters for FasterDecoding/TEAL and microsoft/wina.

Checkout the two repositories under ~/prog-study/upstream. Load the original
source definitions in isolation so the model harnesses stay optional.
"""

import ast
import subprocess
from functools import cache, partial
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


UP = Path.home() / "prog-study/upstream"
PINS = {
    "TEAL": "fb7373c93ac3594817c9ee64d4e08b47430a1822",
    "wina": "f31fcc3b27663b2bca066fde7ac1a7e85380d50d",
}


def source(repo, file):
    root = UP / repo
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != PINS[repo]:
        raise ValueError(f"{root} requires {PINS[repo]}")
    path = root / file
    return path, ast.parse(path.read_text())


@cache
def teal_module():
    path, tree = source("TEAL", "kernels/sparse_gemv.py")
    # Keep the author's configurations, pre-hooks, JIT kernel, and public wrapper.
    end = next(
        i
        for i, node in enumerate(tree.body)
        if isinstance(node, ast.FunctionDef) and node.name == "splitk_sparse_gemv"
    )
    tree.body = tree.body[: end + 1]
    scope = {"__name__": "upstream_teal_gemv", "__file__": str(path)}
    exec(compile(tree, str(path), "exec"), scope)
    return scope


@cache
def wina_mask():
    path, tree = source("wina", "utils/utils.py")
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "SparsifyFn"
    ]
    scope = {"torch": torch, "nn": nn}
    exec(compile(tree, str(path), "exec"), scope)
    return scope["SparsifyFn"]


def teal(x, w_col, calibration, pct):
    # Fit the scalar cutoff on held-apart calibration tokens.
    cutoff = (
        float(torch.quantile(calibration.float().abs(), 1 - pct / 100).half())
        if pct < 100
        else 0.0
    )
    gemv = teal_module()["splitk_sparse_gemv"]
    fn = partial(gemv, x[:, None], w_col, cutoff, int((1 - pct / 100) // 0.05))
    return fn, x.abs() > cutoff


def wina(x, w, pct):
    # microsoft/wina/wina/mlp.py uses a scalar 1 for the Down projection.
    selector = wina_mask()(sparse_mode="wina", mask_by="topk").to(x.device)
    selector.set_threshold(1 - pct / 100)
    scale = torch.tensor(1.0, device=x.device)
    hidden = x[:, None]

    def mask():
        return selector(hidden * scale)

    def forward():
        return F.linear(hidden * mask(), w)

    return forward, mask().reshape_as(x).bool()

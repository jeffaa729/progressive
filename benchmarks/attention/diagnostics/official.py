"""Run upstream per-query attention on already projected Qwen3 Q, K, V.

Checkout mit-han-lab/quest and graphcore-research/sparq-gpt-fast (with-sparq)
in ~/prog-study/upstream. Quest evaluation materializes dense logits.
Keep it as a numerical reference, separate from sparse speed comparisons.
"""

import ast
import importlib
import math
import os
import subprocess
import sys
from functools import cache
from types import SimpleNamespace

import torch
from torch import nn

from benchmarks.attention.config import DATA

UP = DATA / "upstream"
PINS = {
    "quest": "01c1623bf9395009520874e989e29f683203b357",
    "sparq-gpt-fast": "f2eeb9d10e79d3ffecc48015e55157bab0f6e269",
}


@cache
def references():
    for repo, sha in PINS.items():
        actual = subprocess.check_output(
            ["git", "-C", str(UP / repo), "rev-parse", "HEAD"], text=True
        ).strip()
        assert actual == sha, (repo, actual)
    sys.path.insert(0, str(UP / "sparq-gpt-fast"))
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    return quest_core(), importlib.import_module("sparq")


def quest_core():
    """Extract upstream mask and the contiguous attention part of forward."""
    path = UP / "quest/evaluation/quest_attention.py"
    tree = ast.parse(path.read_text())
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    body = functions["forward"].body

    def assignment(n):
        return ast.unparse(n.targets[0]) if isinstance(n, ast.Assign) else ""

    start = next(i for i, n in enumerate(body) if assignment(n) == "attn_weights")
    end = next(i for i, n in enumerate(body) if assignment(n) == "attn_output")
    wrapper = ast.parse("""def core(self,query_states,key_states,value_states):
    bsz,_,q_len,_=query_states.shape
    kv_seq_len=key_states.shape[-2]
    position_ids=[[torch.tensor(kv_seq_len-1)]]
    attention_mask=None
    return attn_output""")
    wrapper.body[0].body[-1:-1] = body[start : end + 1]
    wrapper.body.insert(0, functions["local_heavy_hitter_mask"])
    scope = dict(torch=torch, nn=nn, math=math)
    exec(compile(wrapper, str(path), "exec"), scope)
    return scope["core"]


def official(name, q, k, v, budget, r=32):
    core, sparq = references()
    # Represent each KV head as a batch item with two independent query heads.
    n = k.shape[1]
    keys, values = [a[0].transpose(0, 1)[:, None].expand(-1, 2, -1, -1) for a in (k, v)]
    query = q.view(8, 2, 1, 128)
    if name == "Quest":
        cfg = SimpleNamespace(
            num_heads=2, head_dim=128, chunk_size=16, token_budget=budget
        )
        y = core(cfg, query, keys, values)
    else:
        mask = torch.ones((1, 1, 1, n), device=q.device, dtype=torch.bool)
        mean = v[0].mean(0, dtype=torch.float32).half()[:, None, None]
        y = sparq.sparq_attn(
            query, keys, keys, values, mean, mask, r, budget, sparq.SparQArgs()
        )
    return y.reshape_as(q)

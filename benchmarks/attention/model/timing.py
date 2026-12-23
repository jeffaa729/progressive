"""GPU-resident Qwen3 decode with one replay per actual token.

Measure all 28 layers, KV append, recent suffix, output projection and argmax.
Prompt prefill, index creation and CUDA graph capture are setup. Use the same
PG19 continuation for each run. Counterbalance order by method and budget.
"""

import argparse
import gc
import json
import math
import statistics

import torch
import torch.nn.functional as F
from flash_attn import flash_attn_with_kvcache
from tokenizers import Tokenizer

from benchmarks.attention.config import DATA, LAB, MODEL
from benchmarks.attention.model.decode import merge, prepare, sparse
from benchmarks.attention.model.qwen3 import finish, model, prefill, project, rms
from benchmarks.attention.model.settings import ARMS, CHUNK
from kernels.attention._pages import build_index


def setup(cache, name, n, steps):
    buffers = []
    for i, base in enumerate(cache):
        kv = torch.zeros((2, n + steps, 8, 128), dtype=torch.float16, device="cuda")
        kv[:, :n].copy_(base)
        op = None
        if i >= 2 and name != "FA2":
            meta = None
            if name == "Progressive":
                meta = torch.cat(
                    [
                        build_index(part[0, None], part[1, None])
                        for part in kv[:, :n].split(CHUNK, 1)
                    ],
                    2,
                )
            query = torch.empty(1, 1, 16, 128, device="cuda", dtype=torch.half)
            op = prepare(query, kv[:, :n], name, meta, transpose=n < 32768)
        buffers.append((kv, op))
    return buffers


def replay(net, buffers, arm, teacher, n, steps, rounds):
    layers, emb, norm, tables = net
    cursor = torch.zeros(1, device="cuda", dtype=torch.long)
    positions = torch.arange(steps, device="cuda")

    def forward():
        pos = cursor + n
        length = (pos + 1).int()
        mask = positions > cursor
        x = emb[teacher[cursor]]
        for (kv, op), w in zip(buffers, layers):
            q, k, v = project(x, w, pos, tables)
            kv[0].index_copy_(0, pos, k)
            kv[1].index_copy_(0, pos, v)
            if op is None:
                y = flash_attn_with_kvcache(
                    q[None], kv[0, None], kv[1, None], cache_seqlens=length
                )
            else:
                parts = sparse(op, q[None], arm)
                y = merge(q[None], kv[0, n:], kv[1, n:], parts, n // CHUNK, mask)
            x = finish(x, y, w)
        logits = F.linear(rms(x, norm), emb)
        token = logits.argmax(-1)
        cursor.add_(1)
        return logits, token

    for _ in range(2):
        cursor.zero_()
        expected = forward()[0].clone()
    cursor.zero_()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result, pred = forward()
    graph.replay()
    torch.testing.assert_close(result, expected, rtol=0.001, atol=0.001)
    # Check that the last generated step and RoPE positions track eager mode.
    for _ in range(steps - 1):
        graph.replay()
    cursor.fill_(steps - 1)
    torch.testing.assert_close(result, forward()[0], rtol=0.001, atol=0.001)
    # Batch-one numerical check on this exact graph, outside the timer.
    cursor.zero_()
    predictions = []
    for _ in range(steps):
        graph.replay()
        predictions.append(result.clone())
    logits = torch.cat(predictions).float().log_softmax(-1)
    nll = -logits.gather(1, teacher[1 : steps + 1, None]).mean()
    blocks = []
    for _ in range(rounds):
        events = [torch.cuda.Event(enable_timing=True) for i in range(steps + 1)]
        for e in events:
            e.record()
        torch.cuda.synchronize()
        cursor.zero_()
        events[0].record()
        for e in events[1:]:
            graph.replay()
            e.record()
        torch.cuda.synchronize()
        times = [s.elapsed_time(t) for s, t in zip(events, events[1:])]
        blocks.append(
            dict(
                mean=events[0].elapsed_time(events[-1]) / steps,
                latency=times,
                last=int(pred),
            )
        )
    return blocks, logits.cpu(), nll.item()


@torch.inference_mode()
def benchmark(length, steps, rounds):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    ids = tok.encode((DATA / "pg19.txt").read_text()).ids
    net = model(MODEL)
    cache, _ = prefill(net, ids[:length])
    teacher = torch.tensor(ids[length : length + steps + 1], device="cuda")
    report = dict(
        n=length,
        steps=steps,
        rounds=rounds,
        arms=ARMS,
        results={},
        device=torch.cuda.get_device_name(),
        sparq_transpose=length < 32768,
    )
    LAB.mkdir(parents=True, exist_ok=True)
    path = LAB / f"decode-{length}.json"
    order = ["FA2", "Quest", "Progressive", "SparQ"]
    dense = None
    for cycle in range(2):
        for name in order[:: 1 if cycle == 0 else -1]:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            buffers = setup(cache, name, length, steps)
            print(
                length,
                name,
                "resident MiB",
                round(torch.cuda.memory_allocated() / 2**20),
                flush=True,
            )
            selected = [arm for arm, param in ARMS.items() if param[0] == name]
            for arm in selected[:: 1 if cycle == 0 else -1]:
                blocks, logits, nll = replay(
                    net, buffers, arm, teacher, length, steps, rounds
                )
                row = report["results"].setdefault(arm, dict(blocks=[]))
                if dense is None:
                    assert arm == "FA2"
                    dense = logits
                row["pg19_ppl"] = math.exp(nll)
                row["kl"] = float((dense.exp() * (dense - logits)).sum(-1).mean())
                row["agree"] = int((dense.argmax(-1) == logits.argmax(-1)).sum())
                row["blocks"].extend(blocks)
                row["ms"] = statistics.median(b["mean"] for b in row["blocks"])
                row["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
                print(
                    arm,
                    round(row["ms"], 3),
                    [round(b["mean"], 2) for b in blocks],
                    flush=True,
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(report))
                tmp.replace(path)
            del buffers


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        benchmark(args.length, args.steps, args.rounds)

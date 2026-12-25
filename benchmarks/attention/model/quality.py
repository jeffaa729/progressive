"""Evaluate Qwen3 with shared dense prefill and streamed KV for scoring.

Use the separate resident timing harness for latency. The first two layers
and recent suffix stay dense. Diagnostics add upstream per-query selectors.
"""

import argparse
import json

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from benchmarks.attention.config import DATA, LAB, MODEL
from benchmarks.attention.diagnostics.official import PINS, official
from benchmarks.attention.model.decode import index_prompt, merge, prepare, sparse
from benchmarks.attention.model.qwen3 import finish, model, prefill, project, rms
from benchmarks.attention.model.settings import ARMS, CHUNK
from benchmarks.attention.model.workloads import decode_answers, questions, score
from kernels.attention.dense.flashattention_base import flashattention_base

CONTROL = ["Q3", "S2"]


def evaluate(net, tok, ids, teacher, steps, arms):
    layers, emb, norm, tables = net
    cache, first = prefill(net, ids)
    n = len(ids)
    cut = n // CHUNK * CHUNK
    assert 8192 <= cut <= 32768 and n + steps < 40960
    b = len(arms)
    sequences = [[first] for _ in arms]
    history = torch.empty(28, 2, b, steps, 8, 128, device="cuda", dtype=torch.half)
    meta = index_prompt(cache, cut)
    summary = []
    qbuf = torch.empty((1, 1, 16, 128), device="cuda", dtype=torch.float16)
    for step in range(steps):
        tokens = [a[-1] for a in sequences] if teacher is None else [teacher[step]] * b
        x = emb[torch.tensor(tokens, device="cuda")]
        for i, w in enumerate(layers):
            q, k, v = project(x, w, n + step, tables)
            base = cache[i].cuda()
            history[i, :, :, step] = torch.stack([k, v])
            ops = {}
            out = []
            for j, arm in enumerate(arms):
                query = q[None, j : j + 1]
                extra = history[i, :, j, : step + 1]
                if i < 2 or arm == "FA2" or arm.startswith("ref"):
                    whole = torch.cat([base, extra], 1)
                    if i < 2 or arm == "FA2":
                        y = flashattention_base(query, whole[0, None], whole[1, None])()
                    else:
                        method, fraction, r = ARMS[arm[3:]]
                        y = official(
                            method,
                            query,
                            whole[0, None],
                            whole[1, None],
                            round(n * fraction / 16) * 16,
                            r,
                        )
                else:
                    method = ARMS[arm][0]
                    if method not in ops:
                        ops[method] = prepare(
                            qbuf,
                            base[:, :cut],
                            method,
                            meta[i].cuda() if method == "Progressive" else None,
                        )
                    parts = sparse(ops[method], query, arm)
                    tail = torch.cat((base[:, cut:], extra), 1)
                    y = merge(query, *tail, parts, cut // CHUNK)
                out.append(y)
            x = finish(x, torch.cat(out), w)
        logits = F.linear(rms(x, norm), emb).float()
        assert torch.isfinite(logits).all()
        greedy = logits.argmax(-1)
        if teacher is not None:
            lp = logits.log_softmax(-1)
            kl = (lp[0].exp() * (lp[0] - lp)).sum(-1)
            summary.append(
                torch.stack(
                    [-lp[:, teacher[step + 1]], kl, (greedy == greedy[0]).float()]
                )
                .cpu()
                .tolist()
            )
        for seq, t in zip(sequences, greedy.tolist()):
            seq.append(t)
        if teacher is None and all(
            any(t in (151643, 151645, 198) for t in seq) for seq in sequences
        ):
            break
    if teacher is not None:
        return {"steps": summary}
    return {"output": decode_answers(tok, arms, sequences)}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    arms = list(ARMS)
    if args.diagnostics:
        arms.extend("ref" + x for x in CONTROL)
    net = model(MODEL)
    LAB.mkdir(parents=True, exist_ok=True)
    path = LAB / "model-quality.json"
    cfg = dict(
        arms=arms,
        params=ARMS,
        pins=PINS if args.diagnostics else {},
        n=args.length,
        teacher_steps=args.tokens,
        model=MODEL.name,
    )
    report = dict(config=cfg, samples=[])
    if args.resume and path.exists():
        report = json.loads(path.read_text())
        assert report["config"] == json.loads(json.dumps(cfg))
    data = list(questions(DATA, args.count))
    data = [
        (name, 0, (DATA / (name + ".txt")).read_text(), []) for name in ("pg19", "wiki")
    ] + sorted(data, key=lambda d: d[1])
    for task, i, prompt, answers in data:
        if any(s["task"] == task and s["index"] == i for s in report["samples"]):
            continue
        ids = tok.encode(prompt).ids
        teacher = None
        if not answers:
            teacher = ids[args.length : args.length + args.tokens + 1]
            assert len(teacher) == args.tokens + 1
            ids = ids[: args.length]
        print(task, i, len(ids), flush=True)
        result = evaluate(net, tok, ids, teacher, args.tokens if teacher else 11, arms)
        if answers:
            result["scores"] = {
                a: max(score(task, p, ans) for ans in answers)
                for a, p in result["output"].items()
            }
            print(result["scores"], flush=True)
        else:
            print(torch.tensor(result["steps"]).mean(0)[:2], flush=True)
        report["samples"].append(
            dict(task=task, index=i, tokens=len(ids), answers=answers, **result)
        )
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2))
        tmp.replace(path)


if __name__ == "__main__":
    main()

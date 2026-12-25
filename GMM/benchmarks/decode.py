"""Teacher-forced step latency and perplexity. Includes all 28 blocks and the vocabulary head."""

import csv
import gc

import numpy as np
import torch
import torch.nn.functional as F

from ..models.decoder import Decoder
from ..models.qwen import OPS, WEIGHTS
from . import RESULTS

LENGTH = 256
POLICIES = {
    "dense": {},
    "down50": {"Down": 50},
    "all60": dict.fromkeys(OPS, 60),
    "all50": dict.fromkeys(OPS, 50),
}


def evaluate(policy, sample):
    model = Decoder(policy, LENGTH)
    ids = torch.tensor(sample, dtype=torch.long, device="cuda")
    g = torch.cuda.CUDAGraph()
    for _ in range(3):
        model.next_logits(ids)
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        logits = model.next_logits(ids)
    g.replay()
    model.pos.zero_()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(LENGTH)
    ]
    output = torch.empty((LENGTH, logits.numel()), dtype=logits.dtype, device="cuda")
    for i, (a, b) in enumerate(events):
        a.record()
        g.replay()
        b.record()
        output[i].copy_(logits[0])
    torch.cuda.synchronize()
    assert model.pos.item() == LENGTH
    assert torch.isfinite(output).all()
    losses = F.cross_entropy(output.float(), ids[1:], reduction="none")
    return (
        np.array([a.elapsed_time(b) for a, b in events]),
        losses.cpu().numpy(),
        output.argmax(1).cpu().numpy(),
    )


def run():
    data = np.load(WEIGHTS / "data" / "ppl.npy")[:2, : LENGTH + 1]
    with (RESULTS / "decode.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sample",
                "policy",
                "steps",
                "median_ms",
                "mean_ms",
                "ppl",
                "agreement_pct",
            ]
        )
        for i, sample in enumerate(data):
            results = {}
            order = list(POLICIES)
            for name in order if i == 0 else order[::-1]:
                gc.collect()
                torch.cuda.empty_cache()
                with torch.cuda.stream(torch.cuda.Stream()):
                    results[name] = evaluate(POLICIES[name], sample)
                print("ran", i, name, flush=True)
            for name, (ms, loss, top) in results.items():
                row = [
                    i,
                    name,
                    LENGTH,
                    np.median(ms),
                    ms.mean(),
                    np.exp(loss.mean()),
                    100 * np.mean(top == results["dense"][2]),
                ]
                writer.writerow(row)
                print(*row, flush=True)
            f.flush()

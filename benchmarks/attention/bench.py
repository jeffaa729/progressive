"""Verify and time one captured 32K decode attention call on CUDA."""

import argparse
import hashlib
import json
import os
import platform
import sys
from functools import partial
from importlib.metadata import version
from math import log
from pathlib import Path

# Allow plain Ubuntu python3 to use the project's installed GPU environment.
if __name__ == "__main__" and sys.prefix == sys.base_prefix:
    python = Path.home() / ".local/share/progressive-attention/venv/bin/python"
    if python.is_file() and Path(sys.executable) != python:
        os.execv(python, [str(python), *sys.argv])

sys.dont_write_bytecode = True
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import triton
from bench_utils import attention_fp32, cuda_bench, load_capture, quality
from torch.nn.attention import SDPBackend, sdpa_kernel

from kernels.attention._common import GROUPS, PAGE, PAGES, D, DecodeBuffers
from kernels.attention._pages import PageBuffers, build_index
from kernels.attention.fixed import fixed
from kernels.attention.flashattention_base import flashattention_base
from kernels.attention.pilot64 import pilot64
from kernels.attention.progressive import FEEDBACK_THRESHOLD, progressive
from kernels.attention.refine_all import refine_all
from kernels.attention.replay_counts import replay_counts
from kernels.attention.sparse import sparse
from kernels.attention.torch_flash import torch_flash
from kernels.attention.triton_dense import triton_dense


def selected_reference(q, k, v, meta, order, counts, sparse):
    """Reconstruct the selected-page answer using one ordinary FP32 softmax."""
    query = q.float().reshape(GROUPS, 2, D) / D**0.5
    keys, values = (
        x.float().view(PAGES, PAGE, GROUPS, D).permute(2, 0, 1, 3) for x in (k, v)
    )
    lo, hi, pk, pv, rk, rv = meta.float().unbind(1)
    if sparse:
        lo, hi = torch.minimum(lo, pk), torch.maximum(hi, pk)
    upper = (query.clamp_min(0) @ hi.mT + query.clamp_max(0) @ lo.mT).amax(1)
    ranked = upper.view_as(order).gather(-1, order)
    assert torch.all(ranked.diff() <= 1e-4), "Page score order"
    ids = torch.arange(order.size(-1), device=q.device).expand_as(order)
    assert torch.equal(order.sort(dim=-1).values, ids), "Page permutation"
    exact = (order.argsort(-1) < counts[..., None]).reshape(GROUPS, 1, PAGES, 1)
    logits = torch.einsum("ghd,gptd->ghpt", query, keys).masked_fill(~exact, -torch.inf)
    if sparse:
        prob = logits.flatten(2).softmax(-1).view_as(logits)
        out = torch.einsum("ghpt,gptd->ghd", prob, values)
    else:
        coarse = torch.stack((query @ pk.mT, query @ rk.mT + log(PAGE - 1)), -1)
        both = torch.cat((logits, coarse.masked_fill(exact, -torch.inf)), -1)
        prob = both.flatten(2).softmax(-1).view_as(both)
        out = torch.einsum("ghpt,gptd->ghd", prob[..., :PAGE], values)
        out += prob[..., PAGE] @ pv + prob[..., PAGE + 1] @ rv
    return out.reshape_as(q)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture", type=Path, default=Path.home() / "progress32/second/layer13.pt"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--flash", choices=("torch", "external"), default="external")
    parser.add_argument(
        "--splits",
        type=int,
        choices=(1, 2, 4, 8, 16, 32, 64),
        default=8,
        help="Parallel KV ranges per head. Each range makes a local stopping decision.",
    )
    parser.add_argument("--warps", type=int, choices=(2, 4), default=2)
    parser.add_argument("--threshold", type=float, default=FEEDBACK_THRESHOLD)
    parser.add_argument(
        "--dense-only", action="store_true", help="Compare FA and exact Triton only"
    )
    parser.add_argument(
        "--extra", action="store_true", help="Include sparse and fixed-budget controls"
    )
    parser.add_argument("--check-only", action="store_true")
    opts = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    q, k, v, _ = load_capture(opts.capture)
    ref = attention_fp32(q, k, v)
    env = {
        "os": platform.freedesktop_os_release()["PRETTY_NAME"],
        "kernel": platform.release(),
        "interpreter": sys.executable,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    if opts.flash == "external":
        env["flash_attn"] = version("flash-attn")
        flash = flashattention_base(q, k, v)
    else:
        flash = torch_flash(q, k, v)

    print(
        f"{env['os']} | {env['gpu']} | {opts.flash} FlashAttention | Triton {triton.__version__}",
        flush=True,
    )
    print(
        f"FP16 32K decode | KV splits per head = {opts.splits} | {opts.warps} warps per CTA",
        flush=True,
    )
    report = {
        "environment": env,
        "flash": opts.flash,
        "capture": str(opts.capture),
        "sha256": hashlib.sha256(opts.capture.read_bytes()).hexdigest(),
        "q_shape": list(q.shape),
        "kv_shape": list(k.shape),
        "dtype": str(q.dtype),
        "splits": opts.splits,
        "warps": opts.warps,
        "threshold": opts.threshold,
        "repeats": opts.repeats,
        "warmup": opts.warmup,
    }
    results = report["results"] = {}
    bench_options = {"repeats": opts.repeats, "warmup": opts.warmup}
    dense = DecodeBuffers(q, k, v, opts.splits, opts.warps)
    cases = {"FlashAttention": flash, "Triton dense": partial(triton_dense, dense)}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for name, run in cases.items():
            error = quality(run(), ref)
            assert error["worst_head_pct"] < 0.1, (name, error)
            results[name] = error

        if not opts.dense_only:
            meta = build_index(k, v)
            report["index_mib"] = meta.nbytes / 2**20
            op = PageBuffers(q, k, v, meta, opts.splits, opts.warps)
            cases["Refine all"] = partial(refine_all, op)
            if opts.extra:
                cases["Sparse"] = partial(sparse, op)
                cases["Fixed"] = partial(fixed, op)
                if op.pages > 64:
                    cases["Pilot64"] = partial(pilot64, op)
            run_progressive = partial(progressive, op, threshold=opts.threshold)
            target = run_progressive().clone()
            counts = op.used.clone()
            assert torch.all((counts > 0) & (counts <= op.pages) & (counts % 8 == 0))
            # Diagnostic only. Replay identical pages while bypassing stop estimation.
            cases["Replay counts"] = partial(replay_counts, op, counts)
            cases["Progressive"] = run_progressive
            for name, run in cases.items():
                if name in results:
                    continue
                result = run().clone()
                used = op.used.clone()
                assert torch.all((used > 0) & (used <= op.pages))
                expected = selected_reference(
                    q, k, v, meta, op.order, used, name == "Sparse"
                )
                check = quality(result, expected)
                assert check["worst_head_pct"] < 0.1, (name, check)
                row = results[name] = quality(result, ref)
                if name == "Refine all":
                    assert row["worst_head_pct"] < 0.1 and torch.all(used == op.pages)
                if name in ("Replay counts", "Progressive"):
                    assert torch.equal(used, counts)
                    torch.testing.assert_close(result, target, rtol=1e-3, atol=1e-4)
                row.update(
                    selected_check=check,
                    pages=used.tolist(),
                    exact_kv_pct=100 * used.float().mean().item() / op.pages,
                )
        if not opts.check_only:
            timings = cuda_bench(cases, **bench_options)
            for name, timing in timings.items():
                results[name].update(timing)
            if not opts.dense_only:
                report["build_index"] = cuda_bench(
                    {"index": partial(build_index, k, v)}, **bench_options
                )["index"]
        assert quality(triton_dense(dense), ref)["worst_head_pct"] < 0.1
        assert torch.all(dense.done == 0)
        if not opts.dense_only:
            assert torch.all(op.done == 0)
            assert torch.equal(target, run_progressive()) and torch.equal(
                op.used, counts
            )

    print(f"{'Method':<17} {'Median us':>10} {'Exact KV':>10} {'L2 error':>10}")
    for name, row in results.items():
        timing = f"{row['median_us']:.1f}" if "median_us" in row else "check"
        print(
            f"{name:<17} {timing:>10} {row.get('exact_kv_pct', 100):>9.2f}% {row['relative_l2_pct']:>9.4f}%"
        )
    if "build_index" in report:
        base = results["Triton dense"]["median_us"]
        progressive_us = results["Progressive"]["median_us"]
        print(
            f"Progressive latency vs Triton dense  {(progressive_us / base - 1) * 100:+.2f}%"
        )
        print(
            f"Reusable KV index  {report['index_mib']:.0f} MiB, build {report['build_index']['median_us'] / 1000:.2f} ms"
        )
    if opts.output:
        opts.output.parent.mkdir(exist_ok=True, parents=True)
        opts.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

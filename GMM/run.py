"""Run one experiment under Ubuntu with python GMM/run.py speed."""

import argparse
import sys
from importlib import import_module
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        nargs="?",
        default="speed",
        choices=[
            "speed",
            "down",
            "profile_down",
            "quality",
            "enhancements",
            "deadline",
            "traffic",
            "summary",
            "decode",
            "capture",
        ],
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.set_float32_matmul_precision("highest")
    (ROOT / "results").mkdir(exist_ok=True)
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    import_module("GMM.benchmarks." + args.experiment).run()


if __name__ == "__main__":
    main()

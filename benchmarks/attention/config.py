"""Local data and output paths shared by the attention benchmarks."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LAB = REPO / ".codex-lab/attention"
SITE = LAB / "dashboard"
CAPTURES = Path.home() / "progress32"
CAPTURE = CAPTURES / "second/layer13.pt"
DATA = Path.home() / "prog-study"
MODEL = Path.home() / "pgemv17/Qwen3-1.7B"

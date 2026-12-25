"""Prepare the Ubuntu benchmark environment before importing the GPU libraries."""

import os
import sys
from pathlib import Path

entry = Path(__file__).resolve()
if (
    sys.argv
    and Path(sys.argv[0]).resolve().parent == entry.parent
    and sys.prefix == sys.base_prefix
):
    python = Path.home() / ".local/share/progressive-attention/venv/bin/python"
    if python.is_file() and Path(sys.executable) != python:
        os.execv(python, [str(python), "-B", *sys.argv])

sys.dont_write_bytecode = True
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
sys.path.insert(0, str(entry.parents[2]))

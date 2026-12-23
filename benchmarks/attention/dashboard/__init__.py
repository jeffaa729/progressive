"""Offline benchmark reports."""

from importlib import import_module
from importlib.util import find_spec


def local_history():
    """Load optional plot dependencies for the local dashboard only."""
    module = f"{__name__}.history"
    return import_module(module) if find_spec(module) else None

"""Matched operating points for Qwen3 decode and captured layer replay."""

CHUNK = 4096
ARMS = {
    "FA2": ("FA2", 0, 0),
    "P1": ("Progressive", 0.00570075307, 0),
    "P2": ("Progressive", 0.02, 0),
    "P3": ("Progressive", 0.06, 0),
    "P4": ("Progressive", 0.2, 0),
    "P5": ("Progressive", 0.6, 0),
    "Q1": ("Quest", 0.75, 0),
    "Q2": ("Quest", 0.25, 0),
    "Q3": ("Quest", 0.125, 0),
    "Q4": ("Quest", 0.0625, 0),
    "S1": ("SparQ", 0.1875, 72),
    "S2": ("SparQ", 0.125, 32),
    "S3": ("SparQ", 0.0625, 16),
    "S4": ("SparQ", 0.03125, 16),
}

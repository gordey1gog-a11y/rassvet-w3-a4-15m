"""DEPTH_IMBALANCE factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DEPTH_IMBALANCE", frame)

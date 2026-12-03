"""DEPTH_OUTER_VOID_ASYMMETRY factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DEPTH_OUTER_VOID_ASYMMETRY", frame)

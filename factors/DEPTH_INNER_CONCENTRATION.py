"""DEPTH_INNER_CONCENTRATION factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DEPTH_INNER_CONCENTRATION", frame)

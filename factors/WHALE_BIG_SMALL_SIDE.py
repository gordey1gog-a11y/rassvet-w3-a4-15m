"""WHALE_BIG_SMALL_SIDE factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("WHALE_BIG_SMALL_SIDE", frame)

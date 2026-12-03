"""CROSS_COIN_BREADTH_EX_SELF factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("CROSS_COIN_BREADTH_EX_SELF", frame)

"""SECOND_TRADE_COUNT factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("SECOND_TRADE_COUNT", frame)

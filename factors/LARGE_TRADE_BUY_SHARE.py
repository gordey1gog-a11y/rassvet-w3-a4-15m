"""LARGE_TRADE_BUY_SHARE factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("LARGE_TRADE_BUY_SHARE", frame)

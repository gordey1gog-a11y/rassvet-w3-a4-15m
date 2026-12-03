"""SECOND_TAKER_SHARE factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("SECOND_TAKER_SHARE", frame)

"""FUNDING_CLOCK_PREMIUM_LOAD factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("FUNDING_CLOCK_PREMIUM_LOAD", frame)

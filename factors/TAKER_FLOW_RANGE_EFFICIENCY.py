"""TAKER_FLOW_RANGE_EFFICIENCY factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("TAKER_FLOW_RANGE_EFFICIENCY", frame)

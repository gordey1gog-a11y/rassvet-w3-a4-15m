"""SECOND_TURNOVER_BURST factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("SECOND_TURNOVER_BURST", frame)

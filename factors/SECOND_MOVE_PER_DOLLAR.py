"""SECOND_MOVE_PER_DOLLAR factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("SECOND_MOVE_PER_DOLLAR", frame)

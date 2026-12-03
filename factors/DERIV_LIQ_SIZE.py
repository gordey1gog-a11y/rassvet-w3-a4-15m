"""DERIV_LIQ_SIZE factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DERIV_LIQ_SIZE", frame)

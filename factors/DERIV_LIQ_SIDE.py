"""DERIV_LIQ_SIDE factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DERIV_LIQ_SIDE", frame)

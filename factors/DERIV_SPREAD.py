"""DERIV_SPREAD factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DERIV_SPREAD", frame)

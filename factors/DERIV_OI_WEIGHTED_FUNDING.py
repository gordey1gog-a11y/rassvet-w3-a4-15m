"""DERIV_OI_WEIGHTED_FUNDING factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DERIV_OI_WEIGHTED_FUNDING", frame)

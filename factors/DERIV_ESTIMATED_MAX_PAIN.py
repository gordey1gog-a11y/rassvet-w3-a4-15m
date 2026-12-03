"""DERIV_ESTIMATED_MAX_PAIN factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DERIV_ESTIMATED_MAX_PAIN", frame)

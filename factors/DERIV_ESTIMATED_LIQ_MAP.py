"""DERIV_ESTIMATED_LIQ_MAP factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DERIV_ESTIMATED_LIQ_MAP", frame)

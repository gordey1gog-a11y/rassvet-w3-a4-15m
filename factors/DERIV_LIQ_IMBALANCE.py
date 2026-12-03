"""DERIV_LIQ_IMBALANCE factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DERIV_LIQ_IMBALANCE", frame)

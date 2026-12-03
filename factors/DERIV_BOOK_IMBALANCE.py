"""DERIV_BOOK_IMBALANCE factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DERIV_BOOK_IMBALANCE", frame)

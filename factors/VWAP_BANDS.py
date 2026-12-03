"""VWAP_BANDS factor. See FACTOR_SPECS.md."""
from .minute import compute as _compute

def compute(frame):
    return _compute("VWAP_BANDS", frame)

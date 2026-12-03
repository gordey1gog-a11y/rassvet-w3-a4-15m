"""AMIHUD factor. See FACTOR_SPECS.md."""
from .minute import compute as _compute

def compute(frame):
    return _compute("AMIHUD", frame)

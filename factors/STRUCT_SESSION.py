"""STRUCT_SESSION factor. See FACTOR_SPECS.md."""
from .minute import compute as _compute

def compute(frame):
    return _compute("STRUCT_SESSION", frame)

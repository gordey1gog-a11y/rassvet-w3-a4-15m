"""TIME_MACRO_WINDOW factor. See FACTOR_SPECS.md."""
from .minute import compute as _compute

def compute(frame):
    return _compute("TIME_MACRO_WINDOW", frame)

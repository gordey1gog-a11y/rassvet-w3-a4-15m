"""TIME_TO_FUNDING factor. See FACTOR_SPECS.md."""
from .minute import compute as _compute

def compute(frame):
    return _compute("TIME_TO_FUNDING", frame)

"""VOLUME_PROFILE factor. See FACTOR_SPECS.md."""
from .minute import compute as _compute

def compute(frame):
    return _compute("VOLUME_PROFILE", frame)

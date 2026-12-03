"""AGG_FILL_FRAGMENTATION factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("AGG_FILL_FRAGMENTATION", frame)

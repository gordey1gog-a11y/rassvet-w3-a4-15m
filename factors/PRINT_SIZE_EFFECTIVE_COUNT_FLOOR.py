"""PRINT_SIZE_EFFECTIVE_COUNT_FLOOR factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("PRINT_SIZE_EFFECTIVE_COUNT_FLOOR", frame)

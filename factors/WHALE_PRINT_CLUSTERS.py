"""WHALE_PRINT_CLUSTERS factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("WHALE_PRINT_CLUSTERS", frame)

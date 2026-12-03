"""WHALE_ICEBERG_LIKE factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("WHALE_ICEBERG_LIKE", frame)

"""EXCHANGE_LEADER factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("EXCHANGE_LEADER", frame)

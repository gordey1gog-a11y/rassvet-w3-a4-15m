"""DERIV_ESTIMATED_CLUSTER_DISTANCE factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("DERIV_ESTIMATED_CLUSTER_DISTANCE", frame)

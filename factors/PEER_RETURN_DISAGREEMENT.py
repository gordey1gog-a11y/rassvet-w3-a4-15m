"""PEER_RETURN_DISAGREEMENT factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("PEER_RETURN_DISAGREEMENT", frame)

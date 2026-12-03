"""OI_CONTRACTION_FLOW_CONFIRM factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("OI_CONTRACTION_FLOW_CONFIRM", frame)

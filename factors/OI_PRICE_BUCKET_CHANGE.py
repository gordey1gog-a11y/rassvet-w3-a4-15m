"""OI_PRICE_BUCKET_CHANGE factor. See FACTOR_SPECS.md."""
from .advanced import compute as _compute

def compute(frame):
    return _compute("OI_PRICE_BUCKET_CHANGE", frame)

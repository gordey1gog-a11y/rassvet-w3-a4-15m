"""UTC availability timestamps, one instrument per call."""
import numpy as np
import pandas as pd

SEAL = 1763164799999
def clock(frame):
    if 'close_time' not in frame:
        raise ValueError('close_time must be UTC epoch milliseconds at feature availability')
    s = frame.close_time
    if not pd.api.types.is_integer_dtype(s) or s.isna().any() or s.duplicated().any() or not s.is_monotonic_increasing or (s > SEAL).any() or (s < 10**12).any():
        raise ValueError('expected unique increasing pre-seal UTC millisecond close_time')
    if 'symbol' in frame and frame.symbol.nunique(dropna=False)>1:
        raise ValueError('one instrument per call')
    return pd.to_datetime(s, unit='ms', utc=True)
def ratio(a,b):
    return a / b.replace(0, np.nan)
def asof_bars(bars, observations, value, available_at, max_age_ms):
    clock(bars)
    right=observations[[available_at,value]].rename(columns={available_at:'source_available_ms'})
    if right.source_available_ms.duplicated().any() or (right.source_available_ms>SEAL).any():
        raise ValueError('ambiguous or post-seal source')
    out=pd.merge_asof(bars[['close_time']],right.sort_values('source_available_ms'),left_on='close_time',right_on='source_available_ms',direction='backward',tolerance=max_age_ms)
    return pd.Series(out[value].to_numpy(),index=bars.index)

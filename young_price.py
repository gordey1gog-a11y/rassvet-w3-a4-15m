"""Rebuild transfer covariates using only complete candles and minute-derived price/flow."""
from pathlib import Path
import sys,json
import pandas as pd
import numpy as np
from features import features
sym=sys.argv[1]
src=next(Path("compact").rglob("bars_enriched.parquet"));b=pd.read_parquet(src)
assert b.index.max()<=1763164799999 and b.index.is_unique and b.index.is_monotonic_increasing
fields=["open","high","low","close","volume","quote_volume","trades","taker_buy_volume","taker_buy_quote","last_min_quote","last_min_delta","last_min_ret"]
allowed=[c for c in fields if c in b]
assert {"open","high","low","close","volume","quote_volume","taker_buy_quote"}<=set(allowed)
price=b[allowed].copy()
out=features(price,{})
# Canonical minute factors can be copied only when their inputs are candle data or the UTC clock.
for c in b:
    if c.startswith("M1__") and not any(x in c for x in ("historical_ticks","announced_event","inferred_min_from_prior_interval")):out[c]=b[c].astype("float32")
years=pd.to_datetime(out.index,unit="ms",utc=True).year
d=Path("young")/sym;d.mkdir(parents=True,exist_ok=True)
for year,part in out.groupby(years):part.to_parquet(d/f"{year}.parquet",compression="zstd")
(d/"transfer_sources.json").write_text(json.dumps({"coin":sym,"rows":len(out),"last_ts":int(b.index.max()),"raw_columns":allowed,"nonempty_features":out.columns[out.notna().any()].tolist(),"external_context":[],"selection":"none, frozen donor rules applied on PC"}))
print(sym,len(out),int(out.notna().any().sum()),flush=True)


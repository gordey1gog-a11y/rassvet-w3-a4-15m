"""Join the canonical one-minute factors, settled funding and peer close series."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
from ingest import COLUMNS, SEAL
from shared_minute import shared_factors
PUBLIC=Path("extra_public")
def save_minutes(path, target):
    with zipfile.ZipFile(path) as z:
        names=[n for n in z.namelist() if n.endswith(".csv")]
        assert len(names)==1
        with z.open(names[0]) as src:
            frames=[]
            for g in pd.read_csv(src,header=None,names=COLUMNS,dtype=str,chunksize=60000):
                g=g.loc[~g.open_time.isin(["open_time","Open time","openTime"])].apply(pd.to_numeric)
                assert g.close_time.max()<=SEAL and (g.close_time==g.open_time+59999).all()
                frames.append(g[["close_time","open","close","high","low","volume","quote_volume"]])
    pd.concat(frames).to_parquet(target,index=False)

def overlay(symbol,b):
    minute=Path("minute_cache")/symbol
    prefix=PUBLIC/symbol
    if (prefix/"prebars.parquet").exists():
        old=pd.read_parquet(prefix/"prebars.parquet")
        assert old.index.max()<b.index.min()
        b=pd.concat([old,b]).sort_index()
    sf=prefix/"settled.parquet"
    fund=pd.read_parquet(sf).sort_values("fundingTime") if sf.exists() else pd.DataFrame()
    s=None
    if len(fund):
        assert fund.fundingTime.max()<=SEAL and fund.fundingTime.is_unique
        stamps=pd.DatetimeIndex(pd.to_datetime(fund.fundingTime,unit="ms",utc=True))
        s=pd.Series(fund.rate.to_numpy(),index=stamps)
        target=pd.to_datetime(b.index,unit="ms",utc=True)
        last=pd.Series(stamps, index=stamps).reindex(target,method="ffill")
        cadence=pd.Series(stamps, index=stamps).diff().dt.round("min")
        cadence.index=stamps
        # Observed prior interval is used only for stale gating. Missing history stays missing.
        if "interval" in fund:
            historical=pd.Series(pd.to_timedelta(fund.interval.to_numpy(),unit="h"), index=stamps)
            cadence=historical.combine_first(cadence)
        age=target-last
        live=(age<=cadence.reindex(target,method="ffill")+pd.Timedelta(seconds=1))
        b["funding_rate"]=s.reindex(target,method="ffill").where(live).to_numpy()
        delta=s.diff().where(cadence.eq(cadence.shift()))
        b["funding_change"]=delta.reindex(target,method="ffill").where(live).to_numpy()
    prior=None
    parts=[]
    paths=sorted(minute.glob("*.parquet"))
    if (prefix/"boundary.parquet").exists(): paths.insert(0,prefix/"boundary.parquet")
    for path in paths:
        f=pd.read_parquet(path)
        assert f.close_time.max()<=SEAL
        f=f.set_index(pd.to_datetime(f.close_time,unit="ms",utc=True)).drop(columns="close_time")
        history=pd.concat([prior,f]) if prior is not None else f
        history=history.loc[~history.index.duplicated(keep="last")].sort_index()
        factor=shared_factors(history,settlements=s)
        t=(factor.index.astype("int64")//1000000) if factor.index.unit=="ns" else np.asarray(factor.index.as_unit("ms").astype("int64"))
        valid=(t%900000==899999)&(factor.index>=f.index.min())
        part=factor.loc[valid].copy()
        part.index=t[valid]
        parts.append(part.add_prefix("M1__"))
        prior=history[history.index>=history.index[-1].normalize()-pd.Timedelta(days=1)].copy()
    if (prefix/"prefactors.parquet").exists(): parts.append(pd.read_parquet(prefix/"prefactors.parquet"))
    if parts: b=b.join(pd.concat(parts).loc[lambda f:~f.index.duplicated(keep="last")])
    ctx={}
    for token in ("btc","eth"):
        p=PUBLIC/("peer_"+token+".parquet")
        if p.exists():
            f=pd.read_parquet(p)
            assert f.index.max()<=SEAL
            ctx[token]=pd.Series(f.close.to_numpy(),index=pd.to_datetime(f.index+1,unit="ms",utc=True))
    return b,ctx

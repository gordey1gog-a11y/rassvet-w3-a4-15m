from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from describe import describe,stats,pivots
from fingerprint import evaluate
def legend(b,sym):
    c=b.close.to_numpy(float);t=b.index.to_numpy(np.int64)
    gap=b.index.to_series().diff().ne(900000).cumsum()
    prev=b.close.groupby(gap).shift()
    tr=pd.concat([b.high-b.low,(b.high-prev).abs(),(b.low-prev).abs()],axis=1).max(axis=1)
    atr=tr.groupby(gap).transform(lambda x:x.rolling(14).mean())/b.close*10000
    complete=describe(b,sym);complete["right_censored"]=False
    cens=[]
    for label,cut in [(f"{k}bp",np.full(len(b),float(k))) for k in (30,60,100,200,400)]+[(f"{k}atr",atr.to_numpy()*k) for k in (1,2,3,5)]:
        ar=np.array(pivots(c,t,cut),dtype=np.int64)
        if not len(ar):continue
        for a,confirm,side,seg in ar[np.r_[ar[1:,3]!=ar[:-1,3],True]]:
            cens.append(dict(coin=sym,threshold=label,pivot_ts=t[a],confirmation_ts=t[confirm],next_pivot_ts=pd.NA,side=side,leg_bp=np.nan,duration_bars=pd.NA,confirmation_lag_bars=confirm-a,max_pullback_bp=np.nan,pullbacks=pd.NA,hour_utc=pd.Timestamp(t[a],unit="ms",tz="UTC").hour,right_censored=True))
    allturn=pd.concat([complete,pd.DataFrame(cens)],ignore_index=True)
    for k in ("next_pivot_ts","duration_bars","pullbacks"):allturn[k]=allturn[k].astype("Int64")
    return allturn,stats(complete,b)

sym=sys.argv[1]
bars=pd.read_parquet(next(Path("reference").rglob("bars_enriched.parquet")))
assert bars.index.max()<=1763164799999 and bars.index.is_monotonic_increasing and bars.index.is_unique
out=Path("surface")/sym;out.mkdir(parents=True,exist_ok=True)
t,s=legend(bars,sym);t.to_parquet(out/"turns.parquet",index=False,compression="zstd")
t["year"]=pd.to_datetime(t.pivot_ts,unit="ms",utc=True).dt.year
counts=t.groupby(["coin","year","threshold"]).size().rename("confirmed_turns").reset_index()
s=s.merge(counts,how="outer");s["confirmed_per_observed_day"]=s.confirmed_turns/s.observed_days
s.to_csv(out/"stats.csv",index=False)
t.groupby(["year","threshold","hour_utc","right_censored"]).size().rename("n").to_csv(out/"hours.csv")
paths=sorted(Path("wide").glob("[0-9][0-9][0-9][0-9].parquet"))
assert paths
evaluate(sym,bars,t,paths,out/"fingerprints")
(out/"surface.json").write_text(json.dumps({"coin":sym,"bars":len(bars),"turns":len(t),"complete":int((~t.right_censored).sum()),"last_ts":int(bars.index.max()),"features":len(json.loads((out/"fingerprints"/"FEATURE_IDS.json").read_text()))}))

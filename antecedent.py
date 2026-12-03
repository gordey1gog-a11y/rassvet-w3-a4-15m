"""Compute same-coin, same-pivot-month case/control frequencies independent of confirmation."""
from pathlib import Path
import sys
import pandas as pd
import fingerprint
from fingerprint import evaluate
sym=sys.argv[1]
src=Path("surface");out=Path("antecedent")/sym
t=pd.read_parquet(src/"turns.parquet")
p=next(Path("compact").rglob("bars_enriched.parquet"));b=pd.read_parquet(p,columns=["close"])
assert b.index.max()<=1763164799999
# sample() preserves the real confirmation and extremum exclusions when choosing the ordinary-bar pool.
old=fingerprint.sample
def centered(turns,ts,symbol):
    import hashlib
    import numpy as np
    clock=pd.to_datetime(ts,unit="ms",utc=True);month=clock.year*100+clock.month;ix=pd.Index(ts)
    a=turns.copy().reset_index(drop=True);a["id"]=np.arange(len(a));a["pos"]=ix.get_indexer(a.pivot_ts)
    a["month"]=month[a.pos];a["size"]=pd.cut(a.leg_bp,[-np.inf,30,60,100,200,400,np.inf],labels=["under30","30_60","60_100","100_200","200_400","400plus"]).astype(str)
    invalid={k:np.unique(np.r_[g.pos.to_numpy(),ix.get_indexer(g.confirmation_ts)]) for k,g in a.groupby("threshold")}
    blocks=[]
    for (rule,m),g in a.groupby(["threshold","month"],sort=True):
        pool=np.setdiff1d(np.flatnonzero(month==m),invalid[rule])
        seed=int.from_bytes(hashlib.sha256(f"A4 prior pivot|{symbol}|{m}|{rule}".encode()).digest()[:8],"little")
        chosen=np.random.default_rng(seed).choice(pool,5*len(g),replace=5*len(g)>len(pool)) if len(pool) else np.full(5*len(g),-1)
        slot=np.tile(np.arange(6,dtype="int8"),len(g));pos=np.empty(len(slot),"int32");pos[slot==0]=g.pos;pos[slot>0]=chosen
        blocks.append(pd.DataFrame({"turn_id":np.repeat(g.id.to_numpy(),6),"slot":slot,"pos":pos,"threshold":rule,"size":np.repeat(g["size"].to_numpy(),6)}))
    df=pd.concat(blocks,ignore_index=True);df["decision_ts"]=np.where(df.pos>=0,ts[np.maximum(df.pos,0)],-1)
    for lag in (1,3,10,30):
        k=df.decision_ts-lag*900000;df["lag"+str(lag)+"_ts"]=k.where(k.isin(ix),-1)
    return a,df
fingerprint.sample=centered
evaluate(sym,b,t,sorted(Path("wide").glob("[0-9][0-9][0-9][0-9].parquet")),out)
import numpy as np
# Prior-pivot bitsets must reproduce the existing case results exactly despite a different control clock.
oldset=pd.read_parquet(src/"fingerprints/REVERSAL_EXPLAINER.parquet",columns=["id","before_pivot_abnormal","before_pivot_observed"])
newset=pd.read_parquet(out/"REVERSAL_EXPLAINER.parquet",columns=oldset.columns.tolist())
assert np.array_equal(oldset,newset)


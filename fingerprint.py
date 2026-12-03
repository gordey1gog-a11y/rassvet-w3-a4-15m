"""Normalize feature snapshots to a shared decision-time tape and encode all abnormal factors by name-indexed bitsets."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
def sample(turns,t,sym):
    idx=pd.Index(t);clock=pd.to_datetime(t,unit="ms",utc=True)
    month=clock.year*100+clock.month
    a=turns.copy().reset_index(drop=True)
    a["id"]=np.arange(len(a))
    a["pos"]=idx.get_indexer(a.confirmation_ts)
    a["month"]=month[a.pos]
    a["size"]=pd.cut(a.leg_bp,[-np.inf,30,60,100,200,400,np.inf],labels=["under30","30_60","60_100","100_200","200_400","400plus"]).astype(str)
    out=[]
    invalid={key:np.unique(np.r_[subset.pos.to_numpy(),idx.get_indexer(subset.pivot_ts)]) for key,subset in a.groupby("threshold")}
    for (rule,m),g in a.groupby(["threshold","month"],sort=True):
        forbidden=invalid[rule]
        pool=np.setdiff1d(np.flatnonzero(month==m),forbidden)
        seed=int.from_bytes(hashlib.sha256(f"A4|{sym}|{m}|{rule}".encode()).digest()[:8],"little")
        chosen=np.random.default_rng(seed).choice(pool,5*len(g),replace=5*len(g)>len(pool)) if len(pool) else np.full(5*len(g),-1)
        p=np.empty(6*len(g),"int32")
        slot=np.tile(np.arange(6,dtype="int8"),len(g))
        p[slot==0]=g.pos;p[slot>0]=chosen
        out.append(pd.DataFrame({"turn_id":np.repeat(g.id.to_numpy(),6),"slot":slot,"pos":p,"threshold":rule,"size":np.repeat(g["size"].to_numpy(),6)}))
    df=pd.concat(out,ignore_index=True)
    df["decision_ts"]=np.where(df.pos>=0,t[np.maximum(df.pos,0)],-1)
    for lag in (1,3,10,30):
        k=df.decision_ts-lag*900000
        df["lag"+str(lag)+"_ts"]=k.where(k.isin(idx),-1)
    return a,df
def evaluate(sym,bars,turns,paths,out):
    out.mkdir(exist_ok=True,parents=True)
    ts=bars.index.to_numpy(dtype=np.int64)
    turns,links=sample(turns,ts,sym)
    links.to_parquet(out/"FINGERPRINT_LINKS.parquet",compression="zstd",index=False)
    valid_links=links[links.pos>=0]
    groups=list(valid_links.groupby(["threshold","size",valid_links.slot.ne(0)],observed=True).indices.items())
    # Rows are bar positions. Matrix columns are threshold, size and case/control.
    import scipy.sparse as sp
    sets=[];pos=[];weights=[]
    for k,(_,indexes) in enumerate(groups):
        p,n=np.unique(valid_links.pos.to_numpy()[indexes],return_counts=True)
        pos.extend(p);sets.extend(np.full(len(p),k));weights.extend(n)
    membership=sp.csr_matrix((np.array(weights,dtype="float64"),(sets,pos)),shape=(len(groups),len(ts)))
    names=sorted(set.union(*[set(pq.ParquetFile(p).schema_arrow.names) for p in paths])-{"close_ts","__index_level_0__"})
    (out/"FEATURE_IDS.json").write_text(json.dumps(names))
    width=(len(names)+7)//8
    bit=np.zeros((len(ts),width),dtype="uint8")
    measured=np.zeros_like(bit)
    clock=pd.to_datetime(ts,unit="ms",utc=True)
    elapsed=clock>=clock[0]+pd.Timedelta(days=30)
    summary=[]
    for start in range(0,len(names),16):
        cols=names[start:start+16]
        data=[]
        for path in paths:
            pf=pq.ParquetFile(path)
            known=set(pf.schema_arrow.names)
            read=[c for c in cols if c in known]
            if not read: continue
            data.append(pd.read_parquet(path,columns=read))
        if not data: continue
        f=pd.concat(data).reindex(index=ts,columns=cols).astype("float64")
        f.index=clock
        rolling=f.rolling("30D",closed="left",min_periods=2)
        z=((f-rolling.mean())/rolling.std().replace(0,np.nan)).abs()
        z.loc[~elapsed]=np.nan
        for lag in (1,3,10,30):
            w=z.rolling(pd.Timedelta(minutes=15*lag),closed="left",min_periods=1).max()
            ok=w.notna().to_numpy();extreme=(w>=2).to_numpy()
            n=membership@ok.astype(float);hits=membership@extreme.astype(float)
            for gi,(group,_) in enumerate(groups):
                for ci,col in enumerate(cols):
                    summary.append((sym,*group,lag,col,int(hits[gi,ci]),int(n[gi,ci])))
            if lag==30:
                packed=np.packbits(extreme,axis=1,bitorder="little")
                bit[:,start//8:start//8+packed.shape[1]]=packed
                packed=np.packbits(ok,axis=1,bitorder="little")
                measured[:,start//8:start//8+packed.shape[1]]=packed
    # Every turn maps to its full antecedent abnormality vector at both clocks.
    idx=pd.Index(ts);cp=idx.get_indexer(turns.confirmation_ts);pp=idx.get_indexer(turns.pivot_ts)
    result=turns[["coin","id","threshold","pivot_ts","confirmation_ts","leg_bp","size"]].copy()
    for prefix,loc in [("before_confirmation",cp),("before_pivot",pp)]:
        result[prefix+"_abnormal"]=[r.tobytes() for r in bit[loc]]
        result[prefix+"_observed"]=[r.tobytes() for r in measured[loc]]
    result.to_parquet(out/"REVERSAL_EXPLAINER.parquet",compression="zstd",index=False)
    res=pd.DataFrame(summary,columns="coin threshold size control lag feature hits observed".split())
    res["frequency"]=res.hits/res.observed.replace(0,np.nan)
    res.to_parquet(out/"comparison.parquet",compression="zstd",index=False)
    print(sym,"turns",len(turns),"controls",int(links.slot.gt(0).sum()),"features",len(names),flush=True)

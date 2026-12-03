"""Batch the same decile and subgroup selection across fixed whole-day-shift seeds."""
import itertools,hashlib,json
import numpy as np
import pandas as pd
from discovery import day_shift,mask

def edges_from_sorted(x,quantiles):
    pos=(len(x)-1)*quantiles
    lo=pos.astype(np.int64);hi=np.minimum(lo+1,len(x)-1)
    w=pos-lo;v=x[lo];u=x[hi];d=u-v
    # NumPy's linear interpolation uses the upper endpoint for weights >= 0.5.
    return np.unique(np.where(w<0.5,v+d*w,u-d*(1-w)))

def family_col(col):
    return col.split("__")[1] if col.startswith(("F_15m__","M1__")) else col

def batch(train,test,ys):
    results=[{} for _ in ys];budgets=np.zeros(len(ys),np.int64)
    quantiles=np.arange(1,10)/10
    finite=[np.isfinite(y) for y in ys]
    for col in train:
        a=train[col].to_numpy(dtype=float);finite_a=np.isfinite(a)
        ids=np.flatnonzero(finite_a)
        if len(ids)<2:continue
        sort=ids[np.argsort(a[ids],kind="stable")]
        cache={};family=family_col(col)
        for i,y in enumerate(ys):
            ordered=sort[finite[i][sort]]
            if len(ordered)<2 or a[ordered[0]]==a[ordered[-1]]:continue
            edges=edges_from_sorted(a[ordered],quantiles);key=edges.tobytes()
            if key not in cache:cache[key]=np.searchsorted(edges,a,side="right").astype(np.int8)
            good=finite_a&finite[i];bins=cache[key][good];m=len(edges)+1
            counts=np.bincount(bins,minlength=m);budgets[i]+=2*np.count_nonzero(counts)
            avg=np.bincount(bins,weights=y[good],minlength=m)/np.where(counts>0,counts,np.nan)
            best=results[i]
            for sign in (-1,1):
                values=sign*avg-16;k=int(np.nanargmax(values))
                if family not in best or values[k]>best[family]["train_net"]:
                    best[family]={"feature":col,"family":family,"side":sign,"low":float(edges[k-1]) if k else -np.inf,"high":float(edges[k]) if k<len(edges) else np.inf,"train_net":float(values[k])}
    out=[]
    for i,(best,y) in enumerate(zip(results,ys)):
        states={}
        if not best:out.append(states);continue
        leaders=sorted(best.values(),key=lambda x:(-x["train_net"],x["feature"]))[:10]
        one=leaders[0];states["DECILE"]=np.where(mask(test,one),one["side"],0).astype("int8")
        keep=[mask(train,v)&finite[i] for v in leaders];testmask=[mask(test,v) for v in leaders]
        for size in (2,3):
            choice=None
            for comb in itertools.combinations(range(len(leaders)),size):
                take=np.logical_and.reduce([keep[j] for j in comb])
                if not take.any():continue
                avg=float(y[take].mean());net=abs(avg)-16;sign=1 if avg>=0 else -1
                budgets[i]+=1
                if choice is None or net>choice[0]:choice=(net,comb,sign)
            if choice:
                _,comb,sign=choice
                states["SUBGROUP_"+str(size)]=np.where(np.logical_and.reduce([testmask[j] for j in comb]),sign,0).astype("int8")
        out.append(states)
    return out,budgets
def check(train,test,ytr,coin):
    from discovery import discover
    t=train.index.to_numpy(dtype=np.int64)
    seeds=list(range(-1,20));ys=[ytr if s==-1 else day_shift(ytr,t,coin,s) for s in seeds]
    states,budgets=batch(train,test,ys)
    errors=[]
    for j,(s,y) in enumerate(zip(seeds,ys)):
        reference,_,ledger=discover(train,test,y,model=False)
        if set(reference)!=set(states[j]) or budgets[j]!=len(ledger):errors.append([s,"budget or method"])
        for method,sig in reference.items():
            if method not in states[j] or not np.array_equal(sig,states[j][method]):errors.append([s,method])
    return {"seeds":len(seeds),"columns":len(train.columns),"train_rows":len(train),"test_rows":len(test),"errors":errors,"trial_budget":budgets.tolist()}


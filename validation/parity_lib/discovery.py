"""Fold-only factor deciles, pair/triple conjunctions, and a shallow boosted model."""
import hashlib
import itertools
import json
import math
import numpy as np
import pandas as pd

def day_shift(y,t,coin,seed):
    if seed is None: return y
    day=t//86400000
    count=int(day.max()-day.min()+1)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f"{coin}|{seed}".encode()).digest()[:8],"little"))
    offset=int(rng.integers(1,count))
    key=((day-day[0]+offset)%count+day[0])*86400000+t%86400000
    return pd.Series(y,index=t).reindex(key).to_numpy()

def mask(x,rule):
    a=x[rule["feature"]].to_numpy(dtype=float)
    lower=-np.inf if rule["low"] is None else rule["low"]
    upper=np.inf if rule["high"] is None else rule["high"]
    return np.isfinite(a)&(a>=lower)&(a<upper)

def discover(train, apply, y, model=True):
    ledger=[];best={};rules={};states={}
    for col in train:
        a=train[col].to_numpy(dtype=float)
        ok=np.isfinite(a)&np.isfinite(y)
        if ok.sum()<2: continue
        x=a[ok];v=y[ok]
        if x.min()==x.max(): continue
        edges=np.unique(np.quantile(x,np.arange(1,10)/10))
        bins=np.searchsorted(edges,x,side="right")
        count=np.bincount(bins,minlength=len(edges)+1)
        means=np.bincount(bins,weights=v,minlength=len(edges)+1)/np.where(count>0,count,np.nan)
        family=col.split("__")[1] if col.startswith(("F_15m__","M1__")) else col
        for sign in (-1,1):
            values=sign*means-16
            for k in np.flatnonzero(count):
                ledger.append((family,col,int(k),sign,int(count[k]),float(values[k])))
            k=int(np.nanargmax(values))
            rule={"feature":col,"family":family,"side":sign,"low":float(edges[k-1]) if k else -np.inf,"high":float(edges[k]) if k<len(edges) else np.inf,"train_net":float(values[k])}
            if family not in best or values[k]>best[family]["train_net"]: best[family]=rule
    if not best: return states,rules,ledger
    leaders=sorted(best.values(),key=lambda x:(-x["train_net"],x["feature"]))[:10]
    # The search ledger keeps all bins. The prespecified strategy applies the training winner.
    rules["DECILE"]=leaders[0];states["DECILE"]=np.where(mask(apply,leaders[0]),leaders[0]["side"],0).astype("int8")
    keep={i:mask(train,r)&np.isfinite(y) for i,r in enumerate(leaders)}
    for size in (2,3):
        choice=None
        for comb in itertools.combinations(range(len(leaders)),size):
            use=np.logical_and.reduce([keep[i] for i in comb])
            if not np.any(use): continue
            avg=float(y[use].mean());sign=1 if avg>=0 else -1
            net=abs(avg)-16
            ledger.append(("SUBGROUP",",".join(leaders[i]["feature"] for i in comb),size,sign,int(use.sum()),net))
            if choice is None or net>choice[0]: choice=(net,comb,sign)
        if choice:
            val,comb,sign=choice
            name=f"SUBGROUP_{size}"
            rules[name]={"side":sign,"parents":[leaders[i] for i in comb],"train_net":val}
            states[name]=np.where(np.logical_and.reduce([mask(apply,leaders[i]) for i in comb]),sign,0).astype("int8")
    if model:
        # Use three training-selected inputs for exact interventional Shapley values
        # over every subset. Background and explanation observations are training-only.
        from sklearn.ensemble import GradientBoostingRegressor
        cols=list(dict.fromkeys(r["feature"] for r in leaders))[:3]
        fill=train[cols].median()
        x=train[cols].fillna(fill).to_numpy(dtype="float32")
        good=np.isfinite(y)&np.isfinite(x).all(axis=1)
        if good.sum()>=2:
            reg=GradientBoostingRegressor(n_estimators=40,max_depth=3,learning_rate=.05,random_state=431,loss="squared_error")
            reg.fit(x[good],y[good])
            pred=reg.predict(apply[cols].fillna(fill).to_numpy(dtype="float32"))
            states["BOOST"]=np.select([pred>16,pred<-16],[1,-1],default=0).astype("int8")
            bg=x[good][np.linspace(0,good.sum()-1,16,dtype=int)]
            examples=x[good][np.linspace(0,good.sum()-1,32,dtype=int)]
            d=len(cols);vc={}
            for subset in range(1<<d):
                vals=np.broadcast_to(bg,(len(examples),*bg.shape)).copy()
                for j in range(d):
                    if subset&(1<<j): vals[:,:,j]=examples[:,None,j]
                vc[subset]=reg.predict(vals.reshape(-1,d)).reshape(len(examples),len(bg)).mean(axis=1)
            shap=np.zeros((len(examples),d))
            for j in range(d):
                for sub in range(1<<d):
                    if sub&(1<<j): continue
                    k=sub.bit_count()
                    shap[:,j]+=(vc[sub|(1<<j)]-vc[sub])*math.factorial(k)*math.factorial(d-k-1)/math.factorial(d)
            assert np.allclose(shap.sum(axis=1)+vc[0],reg.predict(examples))
            rules["BOOST"]={"features":cols,"median":fill.to_dict(),"shap_abs_mean":np.abs(shap).mean(axis=0).tolist(),"model":reg}
            ledger.append(("BOOST","depth3,40 trees",0,0,int(good.sum()),np.nan))
    return states,rules,ledger

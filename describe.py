"""Descriptive close-to-close ZigZag targets. These labels never enter a signal."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
SEAL=1763164799999
@njit
def pivots(c,t,threshold):
    turns=[]
    start=0
    direction=0
    hi=lo=0
    for i in range(len(c)):
        if i==0 or t[i]-t[i-1]!=900000:
            start=i
            direction=0
            hi=lo=i
            continue
        if not np.isfinite(threshold[i]) or threshold[i]<=0:
            hi=lo=i
            continue
        if direction==0:
            if c[i]>=c[hi]: hi=i
            if c[i]<=c[lo]: lo=i
            if np.isfinite(threshold[lo]) and (c[i]/c[lo]-1)*10000>=threshold[lo] and lo<i:
                turns.append((lo,i,1,start))
                direction=1
                hi=i
            elif np.isfinite(threshold[hi]) and (1-c[i]/c[hi])*10000>=threshold[hi] and hi<i:
                turns.append((hi,i,-1,start))
                direction=-1
                lo=i
        elif direction==1:
            if c[i]>=c[hi]: hi=i
            if (1-c[i]/c[hi])*10000>=threshold[hi]:
                turns.append((hi,i,-1,start))
                direction=-1
                lo=i
        else:
            if c[i]<=c[lo]: lo=i
            if (c[i]/c[lo]-1)*10000>=threshold[lo]:
                turns.append((lo,i,1,start))
                direction=1
                hi=i
    return turns

@njit
def pullback(c,starts,ends,sign):
    maxdd=np.zeros(len(starts))
    count=np.zeros(len(starts),dtype=np.int32)
    for k in range(len(starts)):
        favorable=c[starts[k]]
        adverse=False
        for j in range(starts[k]+1,ends[k]+1):
            if (c[j]-favorable)*sign[k]>=0:
                favorable=c[j]
            maxdd[k]=max(maxdd[k],(1-c[j]/favorable)*sign[k]*10000)
            current=(c[j]-c[j-1])*sign[k]<0
            if current and not adverse: count[k]+=1
            adverse=current
    return maxdd,count

def describe(b,symbol):
    c=b.close.to_numpy(dtype=float)
    t=b.index.to_numpy(dtype=np.int64)
    assert t.max()<=SEAL and not b.index.duplicated().any()
    gap=b.index.to_series().diff().ne(900000).cumsum()
    prev=b.close.groupby(gap).shift()
    true_range=pd.concat([b.high-b.low,(b.high-prev).abs(),(b.low-prev).abs()],axis=1).max(axis=1)
    atr=true_range.groupby(gap).transform(lambda x:x.rolling(14).mean())/b.close*10000
    output=[]
    for label,cut in [(str(k)+"bp",np.full(len(b),float(k))) for k in (30,60,100,200,400)]+[(str(k)+"atr",atr.to_numpy()*k) for k in (1,2,3,5)]:
        turns=np.asarray(pivots(c,t,cut),dtype=np.int64)
        if len(turns)<2: continue
        a,confirm,side,seg=turns[:-1].T
        z=turns[1:,0]
        ok=seg==turns[1:,3]
        a,confirm,side,z=a[ok],confirm[ok],side[ok],z[ok]
        dd,count=pullback(c,a,z,side)
        output.append(pd.DataFrame({"coin":symbol,"threshold":label,"pivot_ts":t[a],"confirmation_ts":t[confirm],"next_pivot_ts":t[z],"side":side.astype("int8"),"leg_bp":(c[z]/c[a]-1)*side*10000,"duration_bars":(z-a).astype("int32"),"confirmation_lag_bars":(confirm-a).astype("int32"),"max_pullback_bp":dd,"pullbacks":count,"hour_utc":pd.to_datetime(t[a],unit="ms",utc=True).hour}))
    return pd.concat(output,ignore_index=True) if output else pd.DataFrame()

def stats(turns,b):
    f=turns.copy()
    f["year"]=pd.to_datetime(f.pivot_ts,unit="ms",utc=True).dt.year
    year=pd.to_datetime(b.index,unit="ms",utc=True).year
    exposure=pd.Series(1,index=b.index).groupby(year).sum()/96
    out=f.groupby(["coin","year","threshold"]).agg(n=("leg_bp","size"),leg_p10_bp=("leg_bp",lambda x:x.quantile(.1)),leg_median_bp=("leg_bp","median"),leg_p90_bp=("leg_bp",lambda x:x.quantile(.9)),duration_p10=("duration_bars",lambda x:x.quantile(.1)),duration_median=("duration_bars","median"),duration_p90=("duration_bars",lambda x:x.quantile(.9)),median_pullbacks=("pullbacks","median"),median_pullback_bp=("max_pullback_bp","median"),median_confirm_lag=("confirmation_lag_bars","median")).reset_index()
    out["observed_days"]=out.year.map(exposure)
    out["turns_per_observed_day"]=out.n/out.observed_days
    return out

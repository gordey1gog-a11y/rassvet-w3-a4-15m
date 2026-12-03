"""One-minute factors; a missing minute restarts rolling history."""
import numpy as np
import pandas as pd
from .common import clock,ratio
def _calc(name,x,t):
    c=x.close
    if name=='AMIHUD':
        return ratio(c.pct_change(fill_method=None).abs(),x.quote_volume).rolling(60,min_periods=60).mean()
    if name=='STRUCT_ROUND':
        step=10.**(np.floor(np.log10(c.where(c>0)))-2)
        return (c-(c/step).round()*step)/c*10000
    minute=t.dt.hour*60+t.dt.minute
    if name=='TIME_SESSION':return (minute//480).astype(float)
    if name=='STRUCT_SESSION':
        sid=t.dt.floor('8h')
        anchor=x.open.where((minute%480)==0).groupby(sid).ffill()
        return (c/anchor-1)*10000
    if name=='TIME_MACRO_WINDOW':
        ny=t.dt.tz_convert('America/New_York')
        m=ny.dt.hour*60+ny.dt.minute
        return ((ny.dt.dayofweek<5)&(m.between(510,539)|m.between(600,629)|m.between(840,869))).astype(float)
    if name=='TIME_TO_FUNDING':
        return ((480-(minute%480))-((t.dt.second+t.dt.microsecond/1e6)/60))
    if name=='VWAP_BANDS':
        v=x.volume
        mid=ratio(x.quote_volume.rolling(60).sum(),v.rolling(60).sum())
        price=ratio(x.quote_volume,v)
        var=ratio((v*price.pow(2)).rolling(60).sum(),v.rolling(60).sum())-mid.pow(2)
        res=ratio(c-mid,var.clip(lower=0).pow(.5))
        return res.where(var>32*np.finfo(float).eps*mid.pow(2))
    if name=='VOLUME_PROFILE':
        day=t.dt.normalize()
        anchors={}
        for d,part in x.groupby(day):
            if len(part)!=1440:continue
            px=(part.high+part.low+part.close)/3
            if px.isna().any() or part.volume.isna().any() or part.volume.sum()<=0:continue
            if px.max()==px.min():poc=px.iloc[0]
            else:
                hist,edges=np.histogram(px,bins=32,weights=part.volume)
                k=np.argmax(hist);poc=(edges[k]+edges[k+1])/2
            anchors[d+pd.Timedelta(days=1)]=poc
        prev=day.map(anchors).astype(float)
        return ratio(c-prev,prev)
    raise KeyError(name)
def compute(name,x):
    from .schema import prepare
    x=prepare(x)
    t=clock(x)
    if not ((x.close_time%60000)==59999).all():raise ValueError('expected completed UTC minute bars')
    if not x.index.is_unique:raise ValueError('unique row index required')
    if x.empty:return pd.Series(dtype=float,index=x.index,name=name)
    parts=[]
    for _,chunk in x.groupby(x.close_time.diff().ne(60000).cumsum(),sort=False):
        parts.append(_calc(name,chunk,t.loc[chunk.index]))
    return pd.concat(parts).rename(name)

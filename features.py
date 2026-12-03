"""Catalogue evaluation on complete 15m candles with outcome-free coverage reports."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from study_fast import feature_frame
from study_features import feature_metadata
from ingest import SEAL

def features(b, peer=None):
    idx=pd.to_datetime(b.index+1,unit="ms",utc=True)
    base=b.set_axis(idx).rename(columns={"mark":"mark_price","index_price":"index_price"})
    if "funding_rate" not in base:
        base["funding_rate"]=np.nan
    ctx=peer or {}
    cat=feature_frame(base,"15m",context=ctx)
    cat=cat.drop(columns=cat.filter(regex=r"__CVD__segment_base$").columns)
    additions=[]
    segments=base.index.to_series().diff().ne(pd.Timedelta(minutes=15)).cumsum()
    for _,g in base.groupby(segments):
        c,h,l,v,o=g.close,g.high,g.low,g.quote_volume,g.open
        buy=g.taker_buy_quote
        atr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1).rolling(14).mean()
        extra={"atr":atr,"flow":(2*buy-v)/v.replace(0,np.nan),"body":(c/o-1)*10000}
        def zscore(x,n):
            hist=x.shift().rolling(n)
            return (x-hist.mean())/hist.std().replace(0,np.nan)
        extra["volume_z"]=zscore(v,96)
        extra["flow_z"]=zscore(extra["flow"],96)
        extra["last_min_flow"]=g.last_min_delta/g.last_min_quote.replace(0,np.nan)
        extra["last_min_burst"]=zscore(g.last_min_quote,96)
        extra["last_min_ret"]=g.last_min_ret
        for n in (1,3,10,30):
            extra[f"delta_{n}"]=(2*buy-v).rolling(n).sum()
            extra[f"ret_{n}"]=c.pct_change(n,fill_method=None)*10000
        for n in (8,16,48,96,192,288):
            top=h.shift().rolling(n).max()
            bottom=l.shift().rolling(n).min()
            width=(top-bottom).replace(0,np.nan)
            extra[f"range_pos_{n}"]=(c-bottom)/width
            extra[f"upper_wick_{n}"]=(h-top)/c*10000
            extra[f"lower_wick_{n}"]=(bottom-l)/c*10000
            slope=(c.shift()-c.shift(n))/(n-1)
            # Rolling OLS prediction residual: past-only linear fit and residual extremes.
            x=np.arange(n,dtype=float)
            den=((x-x.mean())**2).sum()
            rolling_slope=c.shift().rolling(n).apply(lambda y: np.dot(y,x-x.mean())/den,raw=True)
            estimate=c.shift().rolling(n).mean()+rolling_slope*(n-x.mean())
            residual=(c-estimate)
            hi=(h-estimate).shift().rolling(n).max()
            lo=(l-estimate).shift().rolling(n).min()
            extra[f"channel_pos_{n}"]=(residual-lo)/(hi-lo).replace(0,np.nan)
            extra[f"slope_{n}"]=rolling_slope/c*10000
        clock=g.index-pd.Timedelta(milliseconds=1)
        for label,zone,hour,minute in [("asia","Asia/Tokyo",9,0),("london","Europe/London",8,0),("new_york","America/New_York",9,30)]:
            local=clock.tz_convert(zone)
            extra[label]=((local.hour*60+local.minute-hour*60-minute)%1440<60).astype(float)
        extra["funding_window"]=(clock.hour%8==0).astype(float)
        for label,freq in [("1h","h"),("4h","4h"),("day","D"),("week","W-SUN"),("month","M"),("year","Y")]:
            if freq in ("h","4h","D"):
                period=clock.floor(freq)
            else:
                period=clock.tz_localize(None).to_period(freq)
            temp=pd.DataFrame({"high":h,"low":l,"k":period},index=g.index)
            hist=temp.groupby("k").agg({"high":"max","low":"min"}).shift()
            # First partial calendar period has no certified full predecessor.
            if len(hist)>1: hist.iloc[1]=np.nan
            extra[f"prior_hi_{label}"]=(c-temp.k.map(hist.high))/c*10000
            extra[f"prior_lo_{label}"]=(c-temp.k.map(hist.low))/c*10000
        additions.append(pd.DataFrame(extra,index=g.index))
    a=pd.concat(additions).add_prefix("A4__")
    frame=pd.concat([cat,a],axis=1).replace([np.inf,-np.inf],np.nan).astype("float32")
    frame.index=b.index
    return frame

def run(sym):
    folder=Path("compact")/sym
    b=pd.read_parquet(folder/"bars.parquet")
    assert b.index.max()<=SEAL
    sf=folder/"funding.parquet"
    if sf.exists():
        fund=pd.read_parquet(sf).sort_values("fundingTime")
        assert fund.fundingTime.max()<=SEAL
        b["funding_rate"]=fund.set_index("fundingTime").rate.reindex(b.index,method="ffill")
    out=Path("features")/sym
    out.mkdir(parents=True,exist_ok=True)
    frame=features(b)
    meta=feature_metadata("15m")
    groups={}
    for col in frame:
        family=meta[col]["family"] if col in meta else "A4_"+col.split("__")[-1].rsplit("_",1)[0].upper()
        groups.setdefault(family,[]).append(col)
    rows=[]
    for year,part in frame.groupby(pd.to_datetime(frame.index,unit="ms",utc=True).year):
        part.to_parquet(out/f"{year}.parquet",compression="zstd")
        for family,cols in groups.items():
            mask=part[cols].notna()
            valid=mask.any(axis=1)
            count=int(valid.sum())
            share=float(mask.to_numpy().mean())
            times=part.index[valid]
            rows.append((sym,family,year,count,share,times.min() if count else None,times.max() if count else None,"EMPTY" if not count else "OK" if share==1 else "PARTIAL",len(cols)))
    pd.DataFrame(rows,columns="coin family year rows_available share_non_null first_ts last_ts status feature_count".split()).to_csv(out/"coverage.csv",index=False)
    print(sym,len(b),len(frame.columns),len(groups),flush=True)

if __name__=="__main__":
    run(sys.argv[1])

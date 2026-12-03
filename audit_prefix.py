"""Calculate native V2 minute series and test two independently truncated prefixes per coin."""
from contextlib import contextmanager
import hashlib,json,os,sys,zipfile,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from ingest import SEAL,COLUMNS,SUM,keys,obtain,compact,unique_bars
from remote_ingest import build
from features import features
from augment import overlay
from factors import compute
NAMES="AMIHUD STRUCT_ROUND STRUCT_SESSION TIME_MACRO_WINDOW TIME_SESSION TIME_TO_FUNDING VOLUME_PROFILE VWAP_BANDS".split()
def main(sym):
    out=Path("audit")/sym;out.mkdir(exist_ok=True,parents=True)
    ref=Path("reference"); compact_path=next(ref.rglob("bars_enriched.parquet"))
    b=pd.read_parquet(compact_path);assert b.index.max()<=SEAL
    times=b.index[b.index>=1577836800000].to_numpy(dtype=np.int64)
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(("A4 raw prefix "+sym).encode()).digest()[:8],"little"))
    cuts=sorted(map(int,rng.choice(times,2,replace=False)))
    build(sym)
    # The source workers store actual raw range bounds in the public archive receipts.
    data=Path("compact")/sym;fresh=pd.read_parquet(data/"bars.parquet")
    minute=Path("minute_cache")/sym
    prior=None;v2=[]
    for path in sorted(minute.glob("*.parquet")):
        f=pd.read_parquet(path);assert f.close_time.max()<=SEAL
        g=pd.concat([prior,f],ignore_index=True) if prior is not None else f
        g=g.drop_duplicates("close_time").sort_values("close_time").reset_index(drop=True)
        s={}
        for name in NAMES:
            s[name]=compute(name,g)
        v=pd.DataFrame(s);v.index=g.close_time
        v=v.loc[(v.index>=f.close_time.min())&(v.index%900000==899999)]
        v2.append(v)
        prior=g.tail(2880)
    if v2:pd.concat(v2).add_prefix("V2__").to_parquet(out/"minute.parquet",compression="zstd")
    manifest=json.loads(Path("public_manifest.json").read_text())[sym]
    results=[]
    for cut in cuts:
        prefix=fresh.loc[:cut].copy()
        # Independently re-read the archive containing the sampled candle. Remove every
        # subsequent minute before OHLC and native fields are reduced.
        stamp=pd.Timestamp(cut,unit="ms",tz="UTC")
        for layer in ("klines","markPriceKlines","indexPriceKlines"):
            items=list(keys(sym,layer,manifest[layer]))
            period=stamp.strftime("%Y-%m-%d") if stamp.strftime("%Y-%m")=="2025-11" else stamp.strftime("%Y-%m")
            matches=[k for v,k in items if v==period]
            if not matches:continue
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/"raw.zip";obtain(matches[0],p)
                with zipfile.ZipFile(p) as z,z.open(z.namelist()[0]) as src:
                    f=pd.read_csv(src,names=COLUMNS,header=None,dtype=str)
                f=f.loc[~f.open_time.isin(["open_time","Open time","openTime"])].apply(pd.to_numeric)
                assert f.close_time.max()<=SEAL
                f=f[f.close_time<=cut]
                assert f.close_time.max()<=cut
                g=f.groupby(f.open_time//900000*900000+899999)
                if layer=="klines":
                    v=g.agg({"open":"first","high":"max","low":"min","close":"last",**dict.fromkeys(SUM,"sum")})
                    v=v[g.close.count()==15]
                    last=f[(f.close_time%900000)==899999].set_index("close_time")
                    v["last_min_quote"]=last.quote_volume;v["last_min_delta"]=2*last.taker_buy_quote-last.quote_volume
                    v["last_min_ret"]=(last.close/last.open-1)*10000
                else:
                    v=g.close.last().where(g.close.count()==15).to_frame("mark" if layer=="markPriceKlines" else "index_price")
                valid=v.index.intersection(prefix.index)
                prefix.loc[valid,v.columns]=v.loc[valid].to_numpy()
        # Minute features also receive a physically truncated native tape.
        original=Path("minute_cache")/sym
        saved=Path("saved_minute_cache")/sym
        saved.parent.mkdir(exist_ok=True);original.rename(saved);original.mkdir()
        try:
            for p in sorted(saved.glob("*.parquet")):
                if p.stem>stamp.strftime("%Y-%m-%d"):continue
                g=pd.read_parquet(p)
                g=g[g.close_time<=cut]
                if not g.empty:g.to_parquet(original/p.name,index=False)
            enriched,ctx=overlay(sym,prefix)
            enriched=enriched.loc[:cut]
            ctx={k:v.loc[:stamp+pd.Timedelta(milliseconds=1)] for k,v in ctx.items()}
            calc=features(enriched,ctx).iloc[-1].copy()
            native=enriched.filter(regex="^M1__").iloc[-1].astype("float32")
            calc=pd.concat([calc,native])
            # Apply identical literal-close clock definitions as the exported series.
            clock=stamp
            fixes={"TIME_HOUR__utc":clock.hour,"TIME_WEEKDAY__utc":clock.weekday(),"FUNDING_CLOCK__fixed_000816":480-(clock.hour*60+clock.minute+clock.second/60+clock.microsecond/60000000)%480}
            for a,z,h in [("tokyo","Asia/Tokyo",540),("london","Europe/London",480),("new_york","America/New_York",570)]:
                local=clock.tz_convert(z);fixes["LOCAL_OPEN_CLOCK__"+a]=(local.hour*60+local.minute-h)%1440
            for k,v in fixes.items():
                if "F_15m__"+k in calc:calc["F_15m__"+k]=np.float32(v)
            fullpath=Path("wide")/f"{stamp.year}.parquet"
            df=pd.read_parquet(fullpath,filters=[("close_ts","==",cut)])
            expected=df.iloc[0];missing=sorted(set(expected.index)-set(calc.index));extra=sorted(set(calc.index)-set(expected.index));calc=calc.reindex(expected.index)
            ok=(calc==expected)|(calc.isna()&expected.isna())
            results.append({"coin":sym,"ts":cut,"features":len(ok),"exact_matches":int(ok.sum()),"missing_columns":missing,"extra_columns":extra,"finite_features":int(expected.notna().sum()),"mismatch":ok.index[~ok].tolist(),"raw_month":period})
            print(sym,cut,int(ok.sum()),len(ok),flush=True)
        finally:
            # Only transient, runner-local files that this verification job owns.
            import shutil
            shutil.rmtree(original);saved.rename(original)
    (out/"prefix.json").write_text(json.dumps(results))
if __name__=="__main__":main(sys.argv[1])

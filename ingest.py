"""Build complete 15-minute bars from sealed one-minute public archives."""
import argparse
import hashlib
import json
import re
import tempfile
import time
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import requests

SEAL = 1763164799999
ROOT = "https://data.binance.vision"
LAYERS = ("klines", "markPriceKlines", "indexPriceKlines", "fundingRate")
FIXED = "BTC ETH SOL XRP TRX LINK ZEC BNB DOGE SUI 1000PEPE WLD ORDI 1000BONK WIF ENA".split()
YOUNG = "HYPE PUMP SPX EIGEN BIO AGT MYX H DOOD JELLYJELLY BLESS COAI UAI JCT".split()
COLUMNS = "open_time open high low close volume close_time quote_volume trades taker_buy_volume taker_buy_quote ignore".split()
SUM = ["volume","quote_volume","trades","taker_buy_volume","taker_buy_quote"]
def allowed(name):
    m = re.search(r"-(\d{4}-\d{2}(?:-\d{2})?)\.zip$", name)
    if not m:
        return False
    date = m[1]
    return (len(date)==7 and date<"2025-11") or (len(date)==10 and date<="2025-11-14")

def local_inventory(symbol,layer):
    result = {}
    for root in (Path("D:/CRYPTO/market_all"),Path("C:/CRYPTO_market_all")):
        for path in (root/layer/symbol).glob("*.zip"):
            if allowed(path.name):
                result.setdefault(path.name,[]).append(str(path))
    return result

def keys(symbol,layer,manifest):
    # Local store uses the same short filenames for index and mark archives.
    periods = sorted({re.search(r"-(\d{4}-\d{2}(?:-\d{2})?)\.zip$", k)[1] for k in manifest})
    for period in periods:
        freq = "monthly" if len(period)==7 else "daily"
        if layer=="fundingRate":
            leaf = f"{symbol}-fundingRate-{period}.zip"
            yield period,f"data/futures/um/{freq}/{layer}/{symbol}/{leaf}"
        else:
            yield period,f"data/futures/um/{freq}/{layer}/{symbol}/1m/{symbol}-1m-{period}.zip"

def obtain(key,tmp):
    assert allowed(key)
    for attempt in range(4):
        try:
            url=f"{ROOT}/{key}"
            checksum=requests.get(url+".CHECKSUM",timeout=30)
            checksum.raise_for_status()
            expected=checksum.text.split()[0].lower()
            assert re.fullmatch(r"[a-f0-9]{64}",expected)
            digest=hashlib.sha256()
            with requests.get(url,stream=True,timeout=60) as response:
                response.raise_for_status()
                with tmp.open("wb") as out:
                    for part in response.iter_content(1<<20):
                        out.write(part)
                        digest.update(part)
            if digest.hexdigest()!=expected:
                raise ValueError(f"Checksum mismatch {key}")
            return expected
        except (requests.RequestException,ValueError):
            if attempt==3: raise
            time.sleep(2**attempt)

def compact(path,layer):
    out=[]
    with zipfile.ZipFile(path) as z:
        members=[n for n in z.namelist() if n.endswith(".csv")]
        if len(members)!=1: raise ValueError(f"Unexpected member count {path}")
        with z.open(members[0]) as source:
            names=["fundingTime","interval","rate"] if layer=="fundingRate" else COLUMNS
            for chunk in pd.read_csv(source,header=None,names=names,dtype=str,chunksize=60000):
                k=names[0]
                header=chunk[k].isin(["open_time","fundingTime","calc_time","Open time","openTime"])
                chunk=chunk.loc[~header].apply(pd.to_numeric,errors="raise")
                ts=chunk[k].astype("int64")
                assert (ts<=SEAL).all() and (ts>1_000_000_000_000).all()
                if layer=="fundingRate":
                    out.append(chunk)
                    continue
                assert (chunk.close_time<=SEAL).all() and (chunk.close_time==ts+59999).all()
                if ts.duplicated().any() or not ts.is_monotonic_increasing or (ts%60000).any():
                    raise ValueError("Invalid minute clock")
                chunk["group"]=ts//900000*900000+899999
                if layer!="klines":
                    agg=chunk.groupby("group").agg(value=("close","last"),n=("close","count"))
                    out.append(agg[agg.n==15].value.rename("mark" if layer=="markPriceKlines" else "index_price").to_frame())
                    continue
                grouped=chunk.groupby("group")
                frame=grouped.agg({"open":"first","high":"max","low":"min","close":"last",**dict.fromkeys(SUM,"sum")})
                frame["last_min_quote"]=grouped.quote_volume.last()
                frame["last_min_delta"]=2*grouped.taker_buy_quote.last()-frame.last_min_quote
                frame["last_min_ret"]=((grouped.close.last()/grouped.open.last())-1)*10000
                complete=grouped[["open","high","low","close"]].count().eq(15).all(axis=1)
                for col in SUM: frame[col]=frame[col].where(grouped[col].count().eq(15))
                assert (chunk[["open","high","low","close"]].dropna()>0).all().all()
                assert not ((chunk.high<chunk[["open","low","close"]].max(axis=1))|(chunk.low>chunk[["open","high","close"]].min(axis=1))).any()
                final=chunk.loc[chunk.close_time==chunk.group].set_index("group")
                frame["last_min_quote"]=final.quote_volume
                frame["last_min_delta"]=2*final.taker_buy_quote-final.quote_volume
                frame["last_min_ret"]=(final.close/final.open-1)*10000
                frame=frame.loc[complete]
                out.append(frame)
    return pd.concat(out) if out else pd.DataFrame()

def unique_bars(f):
    dup=f.loc[f.index.duplicated(keep=False)]
    if not dup.empty and dup.groupby(level=0).nunique(dropna=False).gt(1).any().any():
        raise ValueError("Conflicting overlapping archives")
    return f[~f.index.duplicated(keep="first")].sort_index()

def run(symbol,inventory,out,remote):
    store=out/symbol
    store.mkdir(exist_ok=True,parents=True)
    logs=[]
    frames={}
    with tempfile.TemporaryDirectory() as temp:
        for layer in LAYERS:
            manifest=inventory.get(layer,{})
            parts=[]
            by_period={re.search(r"-(\d{4}-\d{2}(?:-\d{2})?)\.zip$",n)[1]:p for n,p in manifest.items()}
            for period,key in keys(symbol,layer,manifest):
                tmp=Path(temp)/"archive.zip"
                if remote:
                    checksum=obtain(key,tmp)
                    path=tmp
                else:
                    paths=by_period[period]
                    path=Path(paths[0])
                    checksum=""
                    if len(paths)>1:
                        hashes={hashlib.file_digest(open(p,"rb"),"sha256").hexdigest() for p in paths}
                        if len(hashes)!=1: raise ValueError(f"Conflicting source copies {key}")
                part=compact(path,layer)
                logs.append((symbol,layer,period,len(part),checksum))
                parts.append(part)
            if parts:
                f=pd.concat(parts)
                if layer=="fundingRate":
                    f=f.drop_duplicates().sort_values("fundingTime")
                    assert not f.fundingTime.duplicated().any()
                    f.to_parquet(store/"funding.parquet",index=False)
                else:
                    f=unique_bars(f)
                    frames[layer]=f
    if "klines" not in frames: raise ValueError(f"No price data for {symbol}")
    bars=frames.pop("klines")
    for f in frames.values(): bars=bars.join(f)
    bars.index.name="close_ts"
    assert bars.index.max()<=SEAL
    bars.to_parquet(store/"bars.parquet")
    pd.DataFrame(logs,columns=["symbol","layer","period","rows","sha256"]).to_csv(store/"sources.csv",index=False)
    print(f"{symbol} bars={len(bars)} first={bars.index.min()} last={bars.index.max()}",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--inventory",action="store_true")
    parser.add_argument("--local",action="store_true")
    parser.add_argument("--symbols",nargs="*")
    parser.add_argument("--out",type=Path,default=Path("compact"))
    args=parser.parse_args()
    file=Path("inventory.json")
    if args.inventory:
        symbols=args.symbols or [x+"USDT" for x in FIXED+YOUNG]
        manifest={s:{k:local_inventory(s,k) for k in LAYERS} for s in symbols}
        file.write_text(json.dumps(manifest),encoding="utf-8")
        # Only archive basenames are sent to the runner.
        public={s:{k:{n:[] for n in v} for k,v in ls.items()} for s,ls in manifest.items()}
        Path("public_manifest.json").write_text(json.dumps(public),encoding="utf-8")
        print(f"Inventoried {len(symbols)} symbols")
    else:
        manifest=json.loads((file if args.local else Path("public_manifest.json")).read_text())
        for sym in args.symbols: run(sym,manifest[sym],args.out,not args.local)

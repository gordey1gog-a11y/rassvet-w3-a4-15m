"""Download independent verified public archives concurrently, then reduce in date order."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import pandas as pd
from ingest import SEAL, LAYERS, keys, compact, obtain, unique_bars
from augment import save_minutes
import requests

def build(sym):
    listing=json.loads(Path("public_manifest.json").read_text())[sym]
    folder=Path("compact")/sym
    folder.mkdir(exist_ok=True,parents=True)
    records=[]
    frames={}
    def one(task):
        period,key=task
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"public.zip"
            digest=obtain(key,p)
            f=compact(p,layer)
            if layer=="klines":
                cache=Path("minute_cache")/sym
                cache.mkdir(parents=True,exist_ok=True)
                save_minutes(p,cache/(period+".parquet"))
            return period,digest,f
    for layer in LAYERS:
        pieces=[]
        items=list(keys(sym,layer,listing[layer]))
        with ThreadPoolExecutor(max_workers=5) as pool:
            for period,digest,f in pool.map(one,items):
                pieces.append(f)
                records.append((sym,layer,period,len(f),digest))
        if not pieces: continue
        data=pd.concat(pieces)
        if layer=="fundingRate":
            data=data.drop_duplicates().sort_values("fundingTime")
            assert not data.fundingTime.duplicated().any()
            data.to_parquet(folder/"funding.parquet",index=False)
        else:
            frames[layer]=unique_bars(data)
        print(sym,layer,len(data),flush=True)
    base=frames.pop("klines")
    for f in frames.values(): base=base.join(f)
    base.index.name="close_ts"
    assert base.index.max()<=SEAL
    base.to_parquet(folder/"bars.parquet")
    pd.DataFrame(records,columns=["symbol","layer","period","rows","sha256"]).to_csv(folder/"sources.csv",index=False)
if __name__=="__main__":
    build(sys.argv[1])

from pathlib import Path
import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
root=Path("incoming");out=Path("index")
for d in (out,Path("targets"),Path("reversals")):d.mkdir(exist_ok=True)
coins=[];year=[];hours=[];prefix=[];maps={};freq=[];scope=[]
turn_files=[];rev_files=[]
for folder in sorted(root.glob("surface-*")):
    sym=folder.name.split("-",1)[1]
    record=json.loads((folder/"surface.json").read_text())
    assert record["last_ts"]<=1763164799999 and record["coin"]==sym
    coins.append(record);fp=folder/"fingerprints"
    maps[sym]=json.loads((fp/"FEATURE_IDS.json").read_text())
    year.append(pd.read_csv(folder/"stats.csv"));hours.append(pd.read_csv(folder/"hours.csv").assign(coin=sym))
    turn_files.append(folder/"turns.parquet");rev_files.append(fp/"REVERSAL_EXPLAINER.parquet")
    ct=pd.read_parquet(fp/"comparison.parquet",filters=[("threshold","==","100bp")])
    v=ct.groupby(["coin","feature","lag","control"],as_index=False)[["hits","observed"]].sum()
    freq.append(v)
    links=pq.ParquetFile(fp/"FINGERPRINT_LINKS.parquet").metadata.num_rows
    scope.append({"coin":sym,"rows_including_controls":links,"turns":record["turns"],"requested_controls":record["turns"]*5,"features":len(maps[sym])})
    a=root/("audit-"+sym)/"prefix.json"
    if a.exists():prefix+=json.loads(a.read_text())
assert len(coins)==25 and len(prefix)==50
(out/"strict_prefix.json").write_text(json.dumps(prefix))
(out/"coins.json").write_text(json.dumps(coins));(out/"dictionaries.json").write_text(json.dumps(maps))
pd.concat(year,ignore_index=True).to_csv(out/"turn_stats.csv",index=False)
pd.concat(hours,ignore_index=True).to_csv(out/"turn_hours.csv",index=False)
pd.concat(freq,ignore_index=True).to_parquet(out/"frequency_100bp.parquet",index=False,compression="zstd")
pd.DataFrame(scope).to_csv(out/"fingerprint_scope.csv",index=False)
def merge(files,dest):
    writer=None
    try:
        for p in files:
            for batch in pq.ParquetFile(p).iter_batches(batch_size=65536):
                tbl=pa.Table.from_batches([batch]).replace_schema_metadata(None)
                if writer is None:writer=pq.ParquetWriter(dest,tbl.schema,compression="zstd")
                if tbl.schema!=writer.schema:tbl=tbl.cast(writer.schema)
                writer.write_table(tbl)
    finally:
        if writer:writer.close()
merge(turn_files,Path("targets/turns.parquet"))
merge(rev_files,Path("reversals/catalogue_reversals.parquet"))
print("coins",len(coins),"raw rows",len(prefix),"confirmed turns",sum(x["turns"] for x in coins),flush=True)


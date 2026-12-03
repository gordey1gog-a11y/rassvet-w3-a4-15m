from pathlib import Path
import pandas as pd,json
root=Path("matched");out=Path("combined");out.mkdir()
parts=[];cut=[]
for f in root.glob("pivot-*/comparison.parquet"):
    x=pd.read_parquet(f)
    # Keep the exact sufficient counts for every coin, size, lag, feature and comparison population.
    parts.append(x)
    a=x[x.threshold.eq("100bp")].groupby(["coin","feature","lag","control"],as_index=False)[["hits","observed"]].sum()
    cut.append(a)
assert len(parts)==25
pd.concat(cut,ignore_index=True).to_parquet(out/"pivot_100bp.parquet",index=False,compression="zstd")
import pyarrow as pa,pyarrow.parquet as pq
writer=None
try:
    for x in parts:
        tab=pa.Table.from_pandas(x,preserve_index=False).replace_schema_metadata(None)
        if writer is None:writer=pq.ParquetWriter("pivot_all_sizes.parquet",tab.schema,compression="zstd")
        writer.write_table(tab)
finally:
    if writer:writer.close()


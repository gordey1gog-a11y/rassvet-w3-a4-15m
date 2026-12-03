"""Check alternate null engine on real feature support with seeded synthetic outcomes."""
from pathlib import Path
import numpy as np,pandas as pd,json,os
from parity_lib.discovery import day_shift
import sys
sys.path.insert(0,str(Path(__file__).parent/"parity_lib"))
from fast_null import check
from identical_null import run as gold
from fast_null import batch
sym=os.environ["SYMBOL"]
files=sorted(Path("wide").glob("[0-9][0-9][0-9][0-9].parquet"))
hist=pd.read_parquet(next(f for f in files if int(f.stem)>=2021)).iloc[:96*90]
assert len(hist)>96*25
hist["test_duplicate"]=hist.iloc[:,0]
hist["test_three_levels"]=(np.arange(len(hist))%3).astype(float)
hist["test_all_missing"]=np.nan
idx=hist.index
hist=hist.loc[np.arange(len(hist))%127!=3];a,b=hist.iloc[:int(.67*len(hist))],hist.iloc[int(.67*len(hist)):]
rg=np.random.default_rng(411)
ya=rg.normal(0,51,len(a));yb=rg.normal(0,51,len(b));ya[::109]=np.nan;yb[::83]=np.nan
# Repeat all seed, method and day ledger comparisons with exactly the same synthetic pricing path.
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp);gold(a,b,ya,yb,sym,"test",folder)
    days=pd.read_parquet(folder/"noise_days.parquet")
    budget=pd.read_csv(folder/"noise_budget.csv").set_index("seed")
    proof=json.loads((folder/"noise_reference.json").read_text())
    tt=a.index.to_numpy(dtype=np.int64);te=b.index.to_numpy(dtype=np.int64)
    seeds=list(range(-1,20))
    states,counts=batch(a,b,[ya if s<0 else day_shift(ya,tt,sym,s) for s in seeds])
    import hashlib
    used=0
    for s,signals,count in zip(seeds,states,counts):
        assert count==budget.loc[s,"budget"]
        score=yb if s<0 else day_shift(yb,te,sym,s)
        for method,sig in signals.items():
            support=(sig!=0)&np.isfinite(score)
            if not support.any():continue
            val=sig[support]*score[support]-16
            observed=pd.DataFrame({"day":te[support]//86400000,"ret":val}).groupby("day").ret.agg(["sum","count"])
            actual=days[(days.seed==s)&(days.method==method)].set_index("day")
            assert np.array_equal(actual.index,observed.index) and np.array_equal(actual.n,observed["count"]) and np.array_equal(actual.sum_net,observed["sum"])
            used+=len(actual)
            if s<0:assert hashlib.sha256(np.column_stack([te[support],sig[support].astype("int64")]).tobytes()).hexdigest()==proof[method]["signal_hash"]
    assert used==len(days)
print(json.dumps({"coin":sym,"rows":len(hist),"columns":len(hist.columns),"seeds":21,"matching_days":used,"budgets_equal":True}))


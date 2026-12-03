"""Apply the production discovery function unchanged to real and day-shifted outcomes."""
import hashlib,json
import numpy as np
import pandas as pd
from discovery import discover,day_shift
def run(train,test,ytr,yte,sym,q,out):
    out.mkdir(exist_ok=True,parents=True)
    tt=train.index.to_numpy(np.int64);te=test.index.to_numpy(np.int64)
    budgets=[];days=[];proof={}
    for seed in range(-1,20):
        learn=ytr if seed==-1 else day_shift(ytr,tt,sym,seed)
        score=yte if seed==-1 else day_shift(yte,te,sym,seed)
        signals,rules,trials=discover(train,test,learn,model=False)
        budgets.append((sym,str(q),seed,len(trials)))
        for method,s in signals.items():
            support=(s!=0)&np.isfinite(score)
            if not support.any():continue
            net=s[support]*score[support]-16
            rows=pd.DataFrame({"day":te[support]//86400000,"ret":net})
            sums=rows.groupby("day").ret.agg(["sum","count"])
            for i,z in sums.iterrows():days.append((sym,str(q),seed,method,int(i),float(z["sum"]),int(z["count"])))
            if seed==-1:
                proof[method]={"n":int(support.sum()),"sum_net":float(net.sum()),"signal_hash":hashlib.sha256(np.column_stack([te[support],s[support].astype("int64")]).tobytes()).hexdigest()}
    pd.DataFrame(days,columns=["coin","fold","seed","method","day","sum_net","n"]).to_parquet(out/"noise_days.parquet",index=False,compression="zstd")
    pd.DataFrame(budgets,columns=["coin","fold","seed","budget"]).to_csv(out/"noise_budget.csv",index=False)
    (out/"noise_reference.json").write_text(json.dumps(proof))

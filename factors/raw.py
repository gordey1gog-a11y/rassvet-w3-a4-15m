"""Raw-print enrichments, for callers with retrospective pre-seal aggregate trades."""
import numpy as np
import pandas as pd
from .common import SEAL
def enrich_raw(raw,prior_prints=100):
    """One contract per call. Prior percentile baseline: previous N prints, no current observation."""
    x=raw.sort_values(['transact_time','agg_trade_id'],kind='stable').copy()
    if x.agg_trade_id.duplicated().any() or not x.agg_trade_id.is_monotonic_increasing:raise ValueError('duplicate or disordered aggregate IDs')
    if not x.transact_time.between(10**12,SEAL).all():raise ValueError('invalid timestamp')
    q=x.quantity*x.price
    group=x.transact_time//1000
    side=x.is_buyer_maker
    equal=(x.price==x.price.shift())&(side==side.shift())&(x.transact_time-x.transact_time.shift()<=1000)
    # Right-edge rank inside the preceding reference sample plus the current print.
    pct=(q.rolling(prior_prints+1).rank(method='max')-1)/prior_prints
    cutoff=q.shift().rolling(prior_prints).quantile(.95)
    large=q.where(q>cutoff,0).where(cutoff.notna())
    s=pd.DataFrame({'repeats':equal.astype(float),'pct':pct,'large':large,'large_buy':x.quantity.where((q>cutoff)&~side,0).where(cutoff.notna()),'large_base':x.quantity.where(q>cutoff,0).where(cutoff.notna()),'second_moment':x.price*q})
    g=s.groupby(group)
    out=g.agg(same_price_repeat_count=('repeats','sum'),large_print_percentile=('pct','max'),large_notional=('large','sum'),large_buy_volume=('large_buy','sum'),large_print_volume=('large_base','sum'),sum_price_squared_qty=('second_moment','sum'))
    unknown=g.large.count()!=g.size()
    out.loc[unknown,['large_print_percentile','large_notional','large_print_volume','large_buy_volume']]=np.nan
    times=pd.to_datetime(out.index,unit='s',utc=True)
    v=out.large_notional.set_axis(times)
    cluster=v.rolling('10s').sum().where(v.isna().rolling('10s').sum()==0)
    cluster.loc[times<times[0]+pd.Timedelta(seconds=9)]=np.nan
    out['large_print_cluster_notional']=cluster.to_numpy()
    out['close_time']=out.index*1000+999
    return out.reset_index(drop=True)

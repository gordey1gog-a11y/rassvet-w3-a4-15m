"""Adapters for the December D1/D2 published column names. No implicit time shifts."""
import numpy as np
import pandas as pd
from .common import clock,asof_bars
ALIASES={'timestamp':'close_time','sum_open_interest':'oi','sum_open_interest_value':'oi_usdt',
         'bid_notional_1':'bid1','ask_notional_1':'ask1','bid_notional_5':'bid5','ask_notional_5':'ask5',
         'long_liquidated_notional':'long_liq','short_liquidated_notional':'short_liq'}
def prepare(frame):
    x=frame
    for old,new in ALIASES.items():
        if old in x and new not in x:
            if x is frame:x=x.copy(deep=False)
            x[new]=x[old]
    if 'source_timestamp' in x:
        if (x.source_timestamp>x.close_time).any():raise ValueError('snapshot after availability')
        cols=[col for col in ('bid1','ask1','bid5','ask5') if col in x]
        if cols:
            if x is frame:x=x.copy(deep=False)
            for col in cols:x[col]=x[col].where((x.close_time-x.source_timestamp).between(0,59999))
    if 'large_buy_volume' not in x and 'large_sell_volume' in x and 'large_print_volume' in x:
        x=x.assign(large_buy_volume=x.large_print_volume-x.large_sell_volume)
    if 'large_print_volume' not in x and {'large_buy_volume','large_sell_volume'}<=set(x):
        x=x.assign(large_print_volume=x.large_buy_volume+x.large_sell_volume)
    return x
def join_metrics(minutes,metrics):
    """Previous 5m flow and exact-boundary OI. Signal known at boundary, strictly later entry."""
    x=prepare(minutes);clock(x)
    boundary=(x.close_time//300000+1)*300000
    g=x.groupby(boundary);out=g.agg(close=('close','last'),volume=('volume','sum'),taker_buy_volume=('taker_buy_volume','sum'))
    out=out[g.size()==5].rename_axis('close_time').reset_index()
    o=prepare(metrics);clock(o)
    out['oi']=asof_bars(out,o[['close_time','oi']].rename(columns={'close_time':'available_ms'}),'oi','available_ms',0)
    return out

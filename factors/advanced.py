import numpy as np
import pandas as pd
from .common import clock,ratio
LAYERS={"DEPTH_IMBALANCE":"depth","DERIV_BOOK_IMBALANCE":"quotes","DERIV_ESTIMATED_LIQ_MAP":"est","DERIV_ESTIMATED_CLUSTER_DISTANCE":"est","DERIV_ESTIMATED_MAX_PAIN":"est","DERIV_FUNDING_SPREAD":"fund","DERIV_OI_WEIGHTED_FUNDING":"fund","DERIV_LIQ_IMBALANCE":"liq","DERIV_LIQ_SIDE":"liq","DERIV_LIQ_SIZE":"liq","DERIV_SPREAD":"quotes","EXCHANGE_BASIS":"cross","EXCHANGE_LEADER":"cross","LARGE_TRADE_BUY_SHARE":"ticks","OFI":"ofi","SECOND_MOVE_PER_DOLLAR":"ticks","SECOND_TAKER_SHARE":"ticks","SECOND_TRADE_COUNT":"ticks","SECOND_TURNOVER_BURST":"ticks","WHALE_BIG_SMALL_SIDE":"ticks","WHALE_ICEBERG_LIKE":"ticks","WHALE_LARGE_PRINTS":"ticks","WHALE_PRINT_CLUSTERS":"ticks","DEPTH_OUTER_VOID_ASYMMETRY":"depth","DEPTH_INNER_CONCENTRATION":"depth","OI_CONTRACTION_FLOW_CONFIRM":"est","OI_PRICE_BUCKET_CHANGE":"est","FUNDING_CLOCK_PREMIUM_LOAD":"premium","PRINT_SIZE_EFFECTIVE_COUNT_FLOOR":"ticks","TAKER_FLOW_RANGE_EFFICIENCY":"ticks","AGG_FILL_FRAGMENTATION":"ticks","PEER_RETURN_DISAGREEMENT":"cross","CROSS_COIN_BREADTH_EX_SELF":"breadth"}
def compute(name,x):
    from .schema import prepare
    x=prepare(x)
    t=clock(x)
    layer=LAYERS[name]
    if layer in ('ticks','cross') and (x.close_time%1000!=999).any():raise ValueError('inclusive second closes required')
    if layer in ('ticks','cross') and (x.close_time.diff().dropna()!=1000).any():
        return regular_seconds(name,x)
    if layer=='depth':
        if name in ('DEPTH_IMBALANCE','DEPTH_OUTER_VOID_ASYMMETRY','DEPTH_INNER_CONCENTRATION'):b,a=x.bid1,x.ask1
        if name!='DEPTH_IMBALANCE':B,A=x.bid5,x.ask5
    if layer=='est':
        oi=x.oi
        drop=(-oi.pct_change(fill_method=None)).clip(lower=0).where(x.close_time.diff()==300000)
        buy=ratio(x.taker_buy_volume,x.volume)
        ret=(x.close/x.close.shift(1)-1)*10000
        pressure=drop*(-ret)*buy.where(ret>0,1-buy)
        if name in ('DERIV_ESTIMATED_CLUSTER_DISTANCE','DERIV_ESTIMATED_MAX_PAIN'):
            # Each historical stress observation contributes a center and a weight.
            # A triangular kernel estimates stress concentrated near each center.
            px=pd.concat([x.close.shift(i) for i in range(1,13)],axis=1).to_numpy()
            w=pd.concat([pressure.abs().shift(i) for i in range(1,13)],axis=1).to_numpy()
            eligible=np.isfinite(w).all(axis=1)&(np.nansum(w,axis=1)>0)
            if name=='DERIV_ESTIMATED_CLUSTER_DISTANCE':
                dist=np.abs(px/x.close.to_numpy()[:,None]-1)
                ids=np.argmin(np.where(w>0,dist,np.inf),axis=1)
            else:
                mass=np.zeros_like(w)
                for j in range(12):
                    kernel=np.maximum(0,1-np.abs(px/px[:,j,None]-1)/.0025)
                    mass[:,j]=np.nansum(kernel*w,axis=1)
                ids=np.argmax(np.where(w>0,mass,-np.inf),axis=1)
            anchor=pd.Series(px[np.arange(len(x)),ids],index=x.index)
            near=pain=((ratio(x.close,anchor)-1)*10000).where(eligible)
    if layer=='liq':l,s=x.long_liq,x.short_liq
    if name=='EXCHANGE_LEADER':
        r=np.log(x.close).diff()
        other=np.log(x.other_close).diff()
        lead=r.shift().rolling(300,min_periods=30).corr(other)-other.shift().rolling(300,min_periods=30).corr(r)
    if name=='OFI':
        b,a=x.bid,x.ask
        db,da=b.diff(),a.diff()
        ofi=x.bid_size.where(db>=0,0)-x.bid_size.shift().where(db<=0,0)-x.ask_size.where(da<=0,0)+x.ask_size.shift().where(da>=0,0)
        valid=(b>0)&(a>=b)&(x.bid_size>=0)&(x.ask_size>=0)
        ofi=ofi.where(valid&valid.shift(fill_value=False))
    if name=='DEPTH_IMBALANCE':return (ratio(b-a,b+a)).rename(name)
    if name=='DERIV_BOOK_IMBALANCE':return (ratio(x.bid_size-x.ask_size,x.bid_size+x.ask_size)).rename(name)
    if name=='DERIV_ESTIMATED_LIQ_MAP':return (pressure).rename(name)
    if name=='DERIV_ESTIMATED_CLUSTER_DISTANCE':return (near).rename(name)
    if name=='DERIV_ESTIMATED_MAX_PAIN':return (pain).rename(name)
    if name=='DERIV_FUNDING_SPREAD':return ((x.rate8-x.other_rate8)/8).rename(name)
    if name=='DERIV_OI_WEIGHTED_FUNDING':return (ratio(x.funding_oi_sum,x.oi_usdt_sum)).rename(name)
    if name=='DERIV_LIQ_IMBALANCE':return (ratio(s-l,l+s)).rename(name)
    if name=='DERIV_LIQ_SIDE':return (np.sign(s-l)).rename(name)
    if name=='DERIV_LIQ_SIZE':return (l+s).rename(name)
    if name=='DERIV_SPREAD':return ((2*ratio(x.ask-x.bid,x.ask+x.bid)).where((x.ask>=x.bid)&(x.bid>0))).rename(name)
    if name=='EXCHANGE_BASIS':return (ratio(x.close,x.other_close)-1).rename(name)
    if name=='EXCHANGE_LEADER':return (lead).rename(name)
    if name=='LARGE_TRADE_BUY_SHARE':return (ratio(x.large_buy_volume,x.large_print_volume)).rename(name)
    if name=='OFI':return (ofi).rename(name)
    if name=='SECOND_MOVE_PER_DOLLAR':return (ratio(np.log(x.close).diff().abs(),x.quote_volume)).rename(name)
    if name=='SECOND_TAKER_SHARE':return (ratio(x.taker_buy_volume,x.volume)).rename(name)
    if name=='SECOND_TRADE_COUNT':return (x.trade_count.astype(float)).rename(name)
    if name=='SECOND_TURNOVER_BURST':return (ratio(x.quote_volume,x.quote_volume.shift(1).rolling(60).mean())).rename(name)
    if name=='WHALE_BIG_SMALL_SIDE':return (ratio(x.large_buy_volume,x.large_print_volume)-ratio(x.taker_buy_volume-x.large_buy_volume,x.volume-x.large_print_volume)).rename(name)
    if name=='WHALE_ICEBERG_LIKE':return (ratio(x.agg_trade_count*(1-ratio(x.max_trade_qty,x.volume)),1+10000*(x.high-x.low)/x.open)).rename(name)
    if name=='WHALE_LARGE_PRINTS':return (x.large_print_count.astype(float)).rename(name)
    if name=='WHALE_PRINT_CLUSTERS':return (x.large_print_count.gt(0).where(x.large_print_count.notna()).rolling(10).sum()).rename(name)
    if name=='DEPTH_OUTER_VOID_ASYMMETRY':return (ratio(B-b,B)-ratio(A-a,A)).rename(name)
    if name=='DEPTH_INNER_CONCENTRATION':return (ratio(a+b,A+B)).rename(name)
    if name=='OI_CONTRACTION_FLOW_CONFIRM':return (drop*(2*buy-1).abs()).rename(name)
    if name=='OI_PRICE_BUCKET_CHANGE':return (oi.diff().groupby([t.dt.floor('D'),np.floor(np.log(x.close)/np.log1p(.01))]).cumsum()).rename(name)
    if name=='FUNDING_CLOCK_PREMIUM_LOAD':return (x.premium*10000*((x.close_time%28800000)/28800000)).rename(name)
    if name=='PRINT_SIZE_EFFECTIVE_COUNT_FLOOR':return (ratio(x.volume,x.max_trade_qty)).rename(name)
    if name=='TAKER_FLOW_RANGE_EFFICIENCY':return ((2*ratio(x.taker_buy_volume,x.volume)-1)*ratio(x.close-x.open,x.high-x.low)).rename(name)
    if name=='AGG_FILL_FRAGMENTATION':return (ratio(x.trade_count,x.agg_trade_count)).rename(name)
    if name=='PEER_RETURN_DISAGREEMENT':return ((np.log(x.close).diff()-np.log(x.other_close).diff()).abs()*10000).rename(name)
    if name=='CROSS_COIN_BREADTH_EX_SELF':return (ratio(x.positive_peers,x.known_peers).where(x.known_peers==2)).rename(name)
    raise KeyError(name)
def regular_seconds(name,x):
    if (x.close_time%1000!=999).any():raise ValueError('inclusive second closes required')
    pieces=[]
    prev=x.iloc[:0]
    for _,chunk in x.groupby(x.close_time//86400000,sort=False):
        first=chunk.close_time.iloc[0]
        prior=prev[prev.close_time>=first-302000]
        both=pd.concat([prior,chunk],ignore_index=True)
        grid=np.arange(both.close_time.iloc[0],both.close_time.iloc[-1]+1,1000)
        dense=both.set_index('close_time').reindex(grid).rename_axis('close_time').reset_index()
        out=compute(name,dense)
        take=(chunk.close_time-grid[0])//1000
        pieces.append(pd.Series(out.to_numpy()[take],index=chunk.index,name=name))
        prev=both.tail(302)
    return pd.concat(pieces)

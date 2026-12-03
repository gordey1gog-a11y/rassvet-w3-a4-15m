import numpy as np
import pandas as pd
from .common import clock,ratio
from .schema import prepare
def native(family,frame):
    """Explicit registry variants; callers supply PIT event schedules, session/price-bin data or tick sizes."""
    x=prepare(frame);t=clock(x)
    if family=='TIME_MACRO_WINDOW':
        return ((x.next_release_ms-x.close_time)/60000).where((x.announced_ms<=x.close_time)&(x.next_release_ms>=x.close_time))
    if family=='TIME_TO_FUNDING':
        return ((x.next_settlement_ms-x.close_time)/60000).where((x.funding_announced_ms<=x.close_time)&(x.next_settlement_ms>=x.close_time))
    if family=='TIME_SESSION':
        return x.cash_session_active.where(x.calendar_known_ms<=x.close_time)
    if family=='STRUCT_SESSION':
        return x.previous_cash_session_high.where(x.previous_session_end_ms<x.close_time)
    if family=='STRUCT_ROUND':
        step=x.tick_size*100
        return ratio(x.close-np.floor(ratio(x.close,step))*step,x.atr)
    if family=='VWAP_BANDS':
        day=t.dt.normalize()
        g=x.groupby(day)
        volume=g.volume.cumsum()
        mean=ratio(g.quote_volume.cumsum(),volume)
        var=ratio(g.sum_price_squared_qty.cumsum(),volume)-mean**2
        return ratio(x.close-mean,var.where(var>32*np.finfo(float).eps*mean.pow(2)).pow(.5))
    if family=='VOLUME_PROFILE':
        return ratio(x.close-x.profile_day_poc,x.atr).where(x.profile_available_ms<=x.close_time)
    if family=='WHALE_ICEBERG_LIKE':return x.same_price_repeat_count
    if family=='WHALE_LARGE_PRINTS':return x.large_print_percentile
    if family=='WHALE_PRINT_CLUSTERS':return x.large_print_cluster_notional
    if family=='SECOND_TURNOVER_BURST':return x.turnover_matched_slot_ratio
    if family=='OFI':return x.bid_flow-x.ask_flow
    raise KeyError(family)

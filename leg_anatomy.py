"""Distribution of counter-moves inside completed target legs and pre-extreme case counts."""
from pathlib import Path
import duckdb
out=Path("anatomy");out.mkdir()
con=duckdb.connect(config={"threads":"2"})
con.execute("create view legs as select *, year(epoch_ms(pivot_ts)) as utc_year from read_parquet('targets/turns.parquet') where not right_censored")
con.execute("""copy (select threshold,side,count(*) legs,count(*) filter(where max_pullback_bp>16) above16,
count(*) filter(where max_pullback_bp>32) above32,count(*) filter(where pullbacks=0) straight,
quantile_cont(max_pullback_bp,0.5) median_pullback,quantile_cont(max_pullback_bp,0.9) p90_pullback,
quantile_cont(leg_bp,0.5) median_leg,quantile_cont(duration_bars,0.5) median_duration,
quantile_cont(confirmation_lag_bars,0.5) median_confirmation_lag
from legs group by threshold,side order by threshold,side) to 'anatomy/pooled.csv' (header, delimiter ',')""")
con.execute("""copy (select coin,utc_year,threshold,side,count(*) legs,count(*) filter(where max_pullback_bp>16) above16,
count(*) filter(where max_pullback_bp>32) above32,count(*) filter(where pullbacks=0) straight,
quantile_cont(max_pullback_bp,.5) median_pullback,quantile_cont(max_pullback_bp,.9) p90_pullback
from legs group by all order by coin,utc_year,threshold,side) to 'anatomy/coin_year.csv' (header, delimiter ',')""")
con.execute("""copy (select threshold,size,lag,feature,control,sum(hits)::bigint hits,sum(observed)::bigint observed,count(distinct coin) filter(where observed>0) contributing_coins
from read_parquet('matched/pivot_all_sizes.parquet')
where feature in ('A4__ret_1','A4__volume_z','A4__flow_z','A4__range_pos_16','A4__channel_pos_16') group by all order by all)
to 'anatomy/pre_pivot_by_size.csv' (header, delimiter ',')""")
assert con.execute("select sum(legs) from read_csv_auto('anatomy/pooled.csv')").fetchone()[0]==2453342
print("checked all completed legs and retrospective pivot sizes")


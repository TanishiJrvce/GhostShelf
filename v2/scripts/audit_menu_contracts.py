"""Quantify market-to-simulator menu gaps and recorded unit transformations."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'.deps'))
import duckdb
OUT=ROOT/'results/audit_p0_p4'


def literal(p):return "'"+str(p).replace("'","''")+"'"


def rows(db,sql):
    result=db.execute(sql);keys=[c[0] for c in result.description];return [dict(zip(keys,r)) for r in result.fetchall()]


def main():
    db=duckdb.connect();db.execute("SET memory_limit='2GB'");db.execute('SET threads=1')
    schedules=ROOT/'data/processed/phase2/schedules.parquet';austin=ROOT/'data/lines/restart/austin/verified.parquet'
    menus=rows(db,'SELECT market,model,count(*) AS schedules,max(array_length(breaks)) AS max_breaks,count(*) FILTER(WHERE array_length(breaks)>1) AS multiple_break_schedules,max(array_length(packs)) AS max_pack_options,count(*) FILTER(WHERE array_length(packs)>2) AS more_than_two_pack_schedules FROM read_parquet('+literal(schedules)+') GROUP BY market,model ORDER BY market,model')
    rounding=rows(db,'SELECT count(*) FILTER(WHERE quantity IS NOT NULL AND price_paid IS NOT NULL AND abs(amount-quantity*price_paid)>1e-6*greatest(1,abs(amount))) AS relative_identity_exceptions,count(*) FILTER(WHERE quantity IS NOT NULL AND price_paid IS NOT NULL AND abs(amount-quantity*price_paid)>.00500001) AS beyond_half_cent,max(abs(amount-quantity*price_paid)) AS max_absolute_difference FROM read_parquet('+literal(austin)+')')[0]
    amazon=ROOT/'data/lines/restart/amazon/verified.parquet';families=ROOT/'results/p0/restart/amazon_pack_families_audited.csv';cycles=ROOT/'data/processed/phase2/cycles.parquet'
    transformed=rows(db,'SELECT count(*) AS source_lines,count(*) FILTER(WHERE f.product IS NOT NULL) AS audited_family_lines,sum(v.quantity) AS listing_units,sum(CASE WHEN f.product IS NOT NULL THEN v.quantity*try_cast(f.units_per_listing AS DOUBLE) ELSE v.quantity END) AS expected_cycle_units FROM read_parquet('+literal(amazon)+') v LEFT JOIN read_csv('+literal(families)+',header=true,all_varchar=true) f ON v.product=f.product')[0]
    transformed['actual_cycle_units']=db.execute("SELECT sum(quantity) FROM read_parquet("+literal(cycles)+") WHERE market='amazon'").fetchone()[0]
    result=dict(menu_complexity=menus,austin_amount_identity=rounding,amazon_quantity_mapping=transformed,
        simulator_contract=dict(quantity_breaks_per_item=1,pack_columns=2,price_states=3,training_stock_quantum=.5,
            market_to_simulator_adapter_implemented=False))
    (OUT/'market_simulator_contracts.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))


if __name__=='__main__':main()

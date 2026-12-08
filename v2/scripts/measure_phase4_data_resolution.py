"""Descriptive real-purchase sampling variation, not oracle policy error."""
import argparse
import time
import phase4_runtime as rt
import numpy as np
from phase2_data import connect, literal, records

OUT = rt.OUT/'downstream_calibration'


def bootstrap(active, block, rng, repetitions=400):
    n = len(active); starts = rng.integers(n, size=(repetitions, int(np.ceil(n/block))))
    positions = (starts[:, :, None]+np.arange(block)) % n
    samples = active[positions.reshape(repetitions, -1)[:, :n]].mean(-1)
    return dict(standard_error=float(samples.std(ddof=1)),
        percentile90_absolute_event_probability_change=float(np.quantile(abs(samples-active.mean()), .9)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stage', choices=('dry','full'), default='dry'); args = ap.parse_args()
    if args.stage == 'full':
        import json
        if json.loads((OUT/'real_resolution_dry.json').read_text())['status'] != 'COMPLETE': raise RuntimeError('Run the CPU fixture first.')
    started = time.perf_counter(); rng = np.random.default_rng(930901); control = bootstrap(np.zeros(52), 4, rng)
    if any(control.values()): raise RuntimeError('Constant-sequence bootstrap control failed.')
    db = connect(); db.execute("SET memory_limit='512MB'")
    path = rt.ROOT/'data/processed/phase2/cycles.parquet'
    db.execute('CREATE VIEW cycles AS SELECT * FROM read_parquet('+literal(path)+')')
    # Two 13-week blocks are the minimum needed for the longest resolution probe.
    # Calendar-year strata avoid treating absent source years as no purchases.
    limit = 5 if args.stage == 'dry' else 500
    query = """WITH weekly AS (
      SELECT market,buyer_key,year(date) AS year,date_diff('week',date '2000-01-03',date) AS week
      FROM cycles WHERE market IN ('iowa','online_retail_ii') AND buyer_observed
      GROUP BY ALL), spans AS (
      SELECT market,buyer_key,year,min(week) AS first,max(week) AS last,list(week) AS active
      FROM weekly GROUP BY ALL)
      SELECT *,last-first+1 AS weeks FROM spans"""
    db.execute('CREATE TEMP TABLE spans AS '+query)
    counts = records(db,'SELECT market,count(*) AS buyer_years,count(*) FILTER(WHERE weeks>=26) AS eligible_buyer_years FROM spans GROUP BY market')
    selected = records(db,"SELECT * FROM spans WHERE weeks>=26 QUALIFY row_number() OVER(PARTITION BY market ORDER BY md5(buyer_key||cast(year AS VARCHAR))) <= "+str(limit))
    rows = []
    for row in selected:
        active = np.zeros(row['weeks']); active[np.array(row['active'])-row['first']] = 1
        rows.append(dict(market=row['market'], buyer_key=row['buyer_key'], year=row['year'], observed_span_weeks=len(active),
            weekly_purchase_probability=float(active.mean()), block4=bootstrap(active, 4, rng), block13=bootstrap(active, 13, rng)))
    summary = {}
    for market in ('iowa','online_retail_ii'):
        group = [r for r in rows if r['market'] == market]
        summary[market] = dict(sampled_buyer_years=len(group), **{
            f'block{b}_across_buyers_p90_of_bootstrap_p90': float(np.quantile([r[f'block{b}']['percentile90_absolute_event_probability_change'] for r in group], .9))
            for b in (4,13)})
    rt.dump(OUT/('real_resolution_'+args.stage+'.json'), dict(status='COMPLETE', seconds=time.perf_counter()-started,
        input=str(path.relative_to(rt.ROOT)), input_bytes=path.stat().st_size, counts=counts, summary=summary, records=rows,
        sample_rule='At most 500 deterministic-hash buyer-year spans per market, each at least 26 weeks; dry uses five. No raw rows modified.',
        interpretation='Descriptive block-bootstrap variability of weekly ANY-purchase probabilities within first/last observed purchase in a calendar year.',
        limitations='Not TV of full basket actions; not a lower bound on attainable decoder error. Menus, seasonality and panel attrition can change activity. No coverage claim from this bootstrap.',
        threshold_changed=False))
    print(summary, flush=True)


if __name__ == '__main__': main()

"""Generated Phase 3 report, target tables and standalone scientific figures."""
import csv
import html
import json
import math
import sys
from pathlib import Path
from phase1_plot import render


def rows(folder,name):
    with (folder/name).open(encoding='utf-8',newline='') as source:return list(csv.DictReader(source))


def value(text):
    try:
        v=float(text);return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None


def fmt(row,scale=1,precision=3):
    estimate=value(row.get('estimate'));low=value(row.get('lower'));high=value(row.get('upper'))
    if estimate is None:return 'Not estimable'
    point=f'{estimate*scale:.{precision}f}'
    return point+(f' [{low*scale:.{precision}f}, {high*scale:.{precision}f}]' if low is not None and high is not None else ' [interval unavailable]')


def chart(folder,name,title,xlabel,ylabel,series):
    cleaned=[]
    for label,points in series:
        points=[(float(x),float(y)) for x,y in points if value(x) is not None and value(y) is not None]
        if points:cleaned.append(dict(label=label,points=points))
    path=folder/(name+'_plot.json')
    path.write_text(json.dumps(dict(title=title,xlabel=xlabel,ylabel=ylabel,series=cleaned,reference_x=[])),encoding='utf-8')
    render(path);return name+'.svg'


def build(folder,root):
    folder=Path(folder);root=Path(root);gate=json.loads((folder/'placebo_gate.json').read_text())
    bunch=rows(folder,'bunching_estimates.csv');curves=rows(folder,'bunching_curves.csv')
    events=rows(folder,'event_estimates.csv');slopes=rows(folder,'inventory_slopes.csv');switch=rows(folder,'weekly_transition.csv')
    temporary=rows(folder,'temporary_cut_responses.csv');figures=[]
    retail=rows(folder,'retail_validation_estimates.csv') if (folder/'retail_validation_estimates.csv').exists() else []
    price_validation=rows(folder,'retail_heldout_price_validation.csv') if (folder/'retail_heldout_price_validation.csv').exists() else []
    if retail:
        chosen=[r for r in retail if r['design']=='actual_break_transition' and r['primary']=='True' and r['metric']=='difference']
        figures.append(chart(folder,'P3_retail_validation','Retail: independent-buyer change at the same quantity',
            'Schedule incidence: 1 = all-unit, 2 = incremental','Active minus inactive exact-quantity probability (pp)',
            [(label,[(1 if r['model']=='all_units' else 2,100*value(r[key])) for r in chosen if value(r[key]) is not None])
                for label,key in [('Estimate','estimate'),('95% lower','lower'),('95% upper','upper')]]))
    for market,name in [('online_retail_ii','retail_all_units'),('austin','PO_all_5000')]:
        candidates=[r for r in bunch if r['market']==market and r['name']==name and r['primary']=='True']
        if not candidates:continue
        d=candidates[0]['d'];cells=[r for r in curves if r['d']==d]
        figures.append(chart(folder,'P3_'+market+'_bunching',market+': raw quantity mass (descriptive)',
            'Relative distance from threshold','Line/order comparisons',
            [('Observed',[(r['x'],r['observed']) for r in cells]),('Counterfactual (where identified)',[(r['x'],r['counterfactual']) for r in cells])]))
    cases=[r for r in bunch if r['kind']=='packaging']
    if cases:
        main=max(cases,key=lambda r:int(r['comparisons']));cells=[r for r in curves if r['d']==main['d']]
        figures.append(chart(folder,'P3_case_mass','Iowa: recorded case packaging','Relative bottle distance from one case','Purchase lines',
            [('Observed',[(r['x'],r['observed']) for r in cells]),('Smooth counterfactual',[(r['x'],r['counterfactual']) for r in cells])]))
    for direction in ('cut','rise'):
        selected=[r for r in events if r['market']=='iowa' and r['kind']=='actual' and r['direction']==direction]
        figures.append(chart(folder,'P3_price_'+direction,'Iowa: posted-price '+direction+'s by purchase horizon','Months in purchase horizon',
            'Seasonally adjusted purchase response (%)',[(label,[(int(r['horizon']),100*value(r[key])) for r in selected if value(r[key]) is not None])
                for label,key in [('Estimate','estimate'),('95% lower','lower'),('95% upper','upper')]]))
    selected=[r for r in slopes if r['market']=='iowa' and r['method']=='lagged_OLS' and r['frequency']!='pooled_frequency_strata']
    order={'1-12':1,'13-26':2,'27-39':3,'40+':4}
    figures.append(chart(folder,'P3_inventory','Iowa: out-of-period inventory slopes','Prior-year frequency: 1-12 / 13-26 / 27-39 / 40+ days',
        'Within-product log quantity / log earlier usage slope',[(label,[(order[r['frequency']],r[key]) for r in selected])
            for label,key in [('Estimate','estimate'),('95% lower','lower'),('95% upper','upper')]]))
    selected=[r for r in temporary if r['market']=='iowa']
    figures.append(chart(folder,'P3_temporary','Iowa: temporary posted-cut traces','Months relative to cut','Purchase response (%)',
        [(label,[(int(r['offset']),100*value(r[key])) for r in selected if value(r[key]) is not None])
            for label,key in [('Estimate','estimate'),('95% lower','lower'),('95% upper','upper')]]))
    status='PASS' if gate['passed'] else 'BUILT_PLACEBO_GATE_FAILED'
    md=['# Phase 3 — model-free estimates','',f'Build status: **{status}**. All estimator outputs are built. The placebo gate is **'+('passed' if gate['passed'] else 'not passed')+'** on the identified tests; see the unavailable tests and identification limits below.','',
        'Intervals resample buyer clusters and refit Phase 3 density counterfactuals, product-seasonal factors, fixed-effect regressions and transition regressions. Legacy descriptive targets condition on frozen Phase 2 measurement; the corrected retail contrasts use independently trained buyer-fold menus. These menus are not refit within each bootstrap. Full learned-pipeline uncertainty remains a later requirement. Unknown buyer identities are order-scoped clusters, with that independence assumption explicit.','',
        '## Inventory targets','', '| Market | Prior frequency | Estimator | Slope [95% interval] |','|---|---|---|---|']
    correction=['## Corrected retail quantity test','',
        'The original raw shuffled-menu mass was not a valid zero-effect placebo when real breaks survived the month shuffle. Its old null interpretation is withdrawn; the original result is retained in `revisions/v1` and the overlap diagnostic in `retail_validation_v3/legacy_shuffle_overlap.csv`. The original and intermediate results are retained in revisions/v1 and revisions/v2. The current design additionally requires replicated training-price evidence locally on both sides of the focal quantity, because a global flat fit can overlook rare bulk discounts.','',
        'Menus are learned from separate buyers in two folds. Actual comparisons hold buyer, product, observed description and exact quantity fixed across adjacent months, with common training quantity support and a genuine local break change. Persistent case/pack quantity preferences cancel in that difference. The corrected shifted-menu placebo places a future donor break in earlier consecutive months where neither menu has a nearby break. It uses a within-buyer preperiod difference.','',
        '| Design | Incidence | Evaluated transitions | Held-out buyers | Difference (pp), [95% interval] |','|---|---|---:|---:|---|']
    for row in retail:
        if row['primary']=='True' and row['metric']=='difference':
            correction.append(f"| {row['design']} | {row['model']} | {row['evaluated_pairs']} | {row['buyers']} | {fmt(row,100,2)} |")
    correction+=['','| Independent price validation | Fraction [95% interval] |','|---|---|']
    for row in price_validation:correction.append(f"| {row['metric']} | {fmt(row)} |")
    correction+=['','The retained cohort is recurring purchasers, and the retail catalogue is still unobserved. These are conditional quantity-distribution associations; a placebo non-rejection does not establish exogenous menu assignment. Eligibility and absent paired buyers are explicitly counted. Independent price predictions are reported without selecting buyers on their prediction fit.','']
    md[4:4]=correction
    for row in slopes:
        md.append(f"| {row['market']} | {row['frequency']} | {row['method']} | {fmt(row)} |")
    md+=['','The lag instrument does not establish its own exclusion restriction. First-stage intervals are in `iv_first_stages.csv`. Order-size/gap slopes use actual buyer purchase-day opportunities and retain censored endings as censored.','',
        '## Price-response horizons','', '| Market | Price source | Change | Horizon (months) | Events | Purchase response %, [95% interval] |','|---|---|---|---:|---:|---|']
    for row in events:
        if row['kind']=='actual':md.append(f"| {row['market']} | {row['price_source']} | {row['direction']} | {row['horizon']} | {row['events']} | {fmt(row,100,1)} |")
    md+=['','Iowa actual posted prices are observed in the clean July–October 2025 window. Six- and twelve-month effects are unavailable. The three-month cohort is compared with its own one-month response when calculating fade; different horizon samples are not mistaken for timing. Response fade and temporary-cut traces describe purchases, not observed consumption.','',
        'Retail September 2011 results use inferred transaction-base proxies and are descriptive repricing diagnostics. Amazon posted-price events are not identified from these files. Every requested horizon has an availability status in `event_availability.json`.','',
        '## Weekly transition and conditional cost ratios','', '| Metric | Estimate [95% interval] |','|---|---|']
    for row in switch:md.append(f"| {row['metric']} | {fmt(row)} |")
    md+=['','The empirical transition is the lagged usage where a product is bought on 50% of observed buyer purchase occasions. Its price association can be compared with −1; it is not imposed. The k/h ratio is EOQ-implied under stationary usage, optimal ordering and weekly holding-cost units. It is not a direct observation of buyer costs.','',
        '## Bunching and procurement','',
        'Density estimates, support failures and window sensitivities are in `bunching_estimates.csv`. Case mass is packaging evidence. Raw retail breakpoint mass and its original shuffle are descriptive diagnostics, not the corrected causal/placebo target. Austin distributions are separated by channel and date. A support ceiling does not identify a notch cost.','',
        'Dollar costs in `notch_costs.csv` are conditional isoelastic utility-loss calculations from an observed hole boundary, shown for elasticity assumptions 0.5, 1 and 2. Censored holes yield conditional lower bounds. They are not point-identified compliance costs. Candidate shaving, splitting and contract follow-ups are shares of observed near-threshold orders, with ordinary recurring purchases retained as an alternative. The state-date difference contrast does not confirm the unresolved City implementation date.','',
        '## Placebo gate','',f"Design version {gate.get('design_version',1)}: {gate['status']}. Joint centered-bootstrap max-t intervals control the familywise 95% rejection criterion across estimable primary fake thresholds, fake dates and the corrected shifted-menu preperiod test. Non-rejection is not proof of exact zero.",'',
        '| Placebo | Estimate | Simultaneous interval | Detected nonzero |','|---|---:|---|---|']
    for row in rows(folder,'placebo_tests.csv'):
        if value(row['estimate']) is None or value(row['simultaneous_lower']) is None:
            md.append(f"| {row['test']} | Not estimable | Local support unavailable | — |")
        else:
            md.append(f"| {row['test']} | {value(row['estimate']):.4f} | [{float(row['simultaneous_lower']):.4f}, {float(row['simultaneous_upper']):.4f}] | {row['detected_nonzero']} |")
    md+=['','A failed placebo gate withholds causal interpretations. Descriptive targets remain available for checking the later decoder; the build does not force the placebos to pass.','',
        '[Open gallery](../results/p3/index.html) · [Methods](phase3_methods.md) · [Run manifest](../results/p3/run_manifest.json)']
    (root/'docs/phase3_report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    targets=[]
    for row in retail:
        targets.append(dict(target_family='retail_fixed_quantity_change',evidence='retail_validation_estimates.csv',
            claim_level='CONSISTENT-WITH' if gate['passed'] else 'NOT ESTABLISHED',causal_use_authorized=False,**row))
    for filename,role in [('bunching_estimates.csv','quantity_mass'),('inventory_slopes.csv','inventory_scaling'),
        ('order_size_gap_slopes.csv','order_cycle_association'),('event_estimates.csv','purchase_horizon_response'),('weekly_transition.csv','weekly_transition')]:
        for row in rows(folder,filename):
            targets.append(dict(target_family=role,evidence=filename,claim_level='CONSISTENT-WITH' if role in ('inventory_scaling','order_cycle_association') else
                'PROMISING' if gate['passed'] else 'NOT ESTABLISHED',causal_use_authorized=False,**row))
    keys=list(dict.fromkeys(k for r in targets for k in r))
    with (folder/'model_free_targets.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(targets)
    links=['retail_validation_estimates.csv','retail_heldout_price_validation.csv','retail_validation_v3/design.json',
        'retail_validation_v3/eligibility_counts.csv','retail_validation_v3/cohort_counts.csv','retail_validation_v3/legacy_shuffle_overlap.csv',
        'bunching_estimates.csv','notch_costs.csv','avoidance_shares.csv','threshold_change.csv','event_estimates.csv',
        'event_availability.json','event_eligibility.csv','temporary_cut_responses.csv','purchase_response_fade.csv',
        'inventory_slopes.csv','iv_first_stages.csv','order_size_gap_slopes.csv','weekly_transition.csv','placebo_tests.csv','placebo_gate.json','model_free_targets.csv']
    page='<!doctype html><meta charset="utf-8"><title>Phase 3 estimates</title><style>body{font:16px system-ui;color:#182b43;background:#f4f6fa;max-width:1100px;margin:40px auto;padding:0 24px}section{background:white;border:1px solid #dce2ea;border-radius:12px;padding:24px;margin:24px 0}img{width:100%}a{color:#2356a8}.gate{background:#fff0dc;padding:20px;border-radius:10px}li{margin:6px 0}</style><h1>Model-free estimates</h1><p>Phase 3 · Buyer-bootstrap intervals · Frozen Phase 2 measurement</p><p class="gate">'+html.escape(status+' · '+gate['status'])+'</p><p>Descriptive targets remain available. Causal interpretation requires the placebo gate and the stated institutional assumptions. Long price horizons remain unavailable where posted fields are not observed.</p>'+''.join('<section><img src="'+f+'"></section>' for f in figures)+'<section><h2>Tables and results</h2><ul>'+''.join('<li><a href="'+f+'">'+f+'</a></li>' for f in links)+'</ul></section>'
    (folder/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':build(Path(sys.argv[1]),Path(sys.argv[2]))

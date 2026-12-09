"""Render representative learned cost curves and blind Austin detections."""
import csv
import html
import json
import math
import sys
from pathlib import Path

from phase1_plot import render
from phase2_schedule import total_cost


def build(folder):
    folder=Path(folder);selected={}
    with (folder/'learned_menus.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['model']=='unresolved':
                continue
            key=(row['market'],row['model'])
            if key not in selected or row['lines']>selected[key]['lines']:
                selected[key]=row
    cards=[]
    for i,((market,kind),menu) in enumerate(sorted(selected.items()),1):
        if kind=='pack':
            points=[(p['quantity'],p['cost']/p['quantity']) for p in menu['packs']]
        else:
            qs={menu['q_min'],menu['q_max']}
            if menu['q_max']>menu['q_min']:
                qs.update(math.exp(math.log(menu['q_min'])+i/60*math.log(menu['q_max']/menu['q_min'])) for i in range(61))
            for b in menu['breaks']:
                qs.update((max(menu['q_min'],b*(1-1e-7)),b))
            points=[(q,total_cost(menu,q)/q) for q in sorted(qs)]
        name='P2_menu_'+str(i)
        spec=dict(title=market+': '+kind+' transaction schedule',xlabel='Order quantity / physical items per pack',
            ylabel='Price per source / audited physical item',series=[dict(label=menu['product']+' / '+menu['month'],points=points)],
            reference_x=menu['breaks'])
        path=folder/(name+'_plot.json');path.write_text(json.dumps(spec),encoding='utf-8');render(path)
        cards.append('<section><h2>'+html.escape(market+' · '+kind)+'</h2><p>'+html.escape(menu['product']+' · '+menu['month']+
            f" · {menu['lines']:,} lines · {menu['explained_fraction']:.1%} explained")+'</p><img src="'+name+'.svg"></section>')
    rows=list(csv.DictReader((folder/'detected_discontinuities.csv').open(encoding='utf-8',newline='')))
    series=[]
    for channel in ('PO','CT','DO'):
        points=[(math.log10(float(r['amount'])),float(r['edge_score'])) for r in rows if r['channel']==channel and
            r['period']=='before_2025_09_01' and abs(float(r['log_bin_width'])-.04)<1e-7]
        if points:series.append(dict(label=channel,points=sorted(points)))
    path=folder/'P2_detector_plot.json'
    path.write_text(json.dumps(dict(title='Austin: law-blind edge search before September 2025',
        xlabel='log10 order amount (USD)',ylabel='Signed downward-edge search score',series=series,reference_x=[])),encoding='utf-8')
    render(path)
    cards.append('<section><h2>Austin discovery</h2><p>Candidate search scores, not significance tests. Legal values enter only the separate comparison table.</p><img src="P2_detector.svg"><p><a href="detected_discontinuities.csv">All candidates</a> · <a href="threshold_comparison.csv">Legal/placebo comparison</a></p></section>')
    page='<!doctype html><meta charset="utf-8"><title>Phase 2 build</title><style>body{font:16px system-ui;color:#182b43;background:#f4f6fa;max-width:1080px;margin:40px auto;padding:0 20px}section{background:white;border:1px solid #dce2ea;border-radius:12px;padding:24px;margin:24px 0}img{width:100%}a{color:#2356a8}</style><h1>Schedules and order cycles</h1><p>Phase 2 · Representative fitted menus and blind threshold discovery</p><p>All curves are inferred from transaction prices. Posted catalogue recovery outside observed Iowa fields remains unconfirmed.</p><p><a href="schedules.csv">All schedules</a> · <a href="cycle_summary.csv">Order-cycle summary</a> · <a href="menu_gate.json">Freeze gate</a></p>'+''.join(cards)
    (folder/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':build(sys.argv[1])

"""Lossless observation contract for buyer-level Phase5 inference.

No recorded purchase is not zero consumption. Missing posted prices remain
missing; paid prices never fill them. Returns remain separate observations.
Physical quantities retain source units; capacity/grid choices belong to the
decoder configuration, not an inference from the largest observed purchase.
"""
from datetime import date,timedelta
import math


def buyer_history(rows,observation_start=None,observation_end=None,product_catalog=None):
    if not rows:raise ValueError('A buyer history must contain observations.')
    buyers={(r['market'],r['buyer']) for r in rows}
    if len(buyers)!=1 or next(iter(buyers))[1] is None:
        raise ValueError('Supply one observed buyer per history.')
    keys=sorted(set(product_catalog or [(r['product'],r['quantity_unit']) for r in rows]),key=str)
    if any(product is None or unit is None for product,unit in keys):
        raise ValueError('Physical product and quantity unit are required.')
    dates=[date.fromisoformat(str(r['date'])[:10]) for r in rows]
    first=date.fromisoformat(observation_start) if observation_start else min(dates)
    end=date.fromisoformat(observation_end) if observation_end else max(dates)
    start=first-timedelta(days=first.weekday())
    if end<first or min(dates)<first or max(dates)>end:raise ValueError('Orders lie outside the declared observed window.')
    weeks=(end-start).days//7+1
    purchase=[[0. for _ in keys] for _ in range(weeks)]
    events=[];returns=[];nonpurchases=[];posted=[]
    for r,day in zip(rows,dates):
        quantity=float(r['quantity'])
        if not math.isfinite(quantity):raise ValueError('Nonfinite observed quantity.')
        item=keys.index((r['product'],r['quantity_unit']));week=(day-start).days//7
        event=dict(line_id=r['line_id'],date=day.isoformat(),week=week,item=item,
                   order_id=r.get('order_id'),quantity=quantity,source=r.get('source'),source_row=r.get('source_row'))
        if r.get('is_return') or quantity<0:returns.append(event)
        elif r.get('is_nonpurchase'):nonpurchases.append(event)
        else:
            purchase[week][item]+=quantity;events.append(event)
        price=r.get('posted_price')
        if price is not None:
            if not math.isfinite(float(price)) or float(price)<0:raise ValueError('Invalid posted price.')
            posted.append(dict(line_id=r['line_id'],item=item,date=day.isoformat(),price=float(price),provenance=r.get('posted_price_provenance')))
    market,buyer=next(iter(buyers))
    return dict(market=market,buyer=buyer,start=start.isoformat(),weeks=weeks,products=[dict(product=p,unit=u) for p,u in keys],
                recorded_purchase_quantities=purchase,purchase_events=events,return_events=returns,nonpurchase_events=nonpurchases,
                posted_price_observations=posted,input_rows=len(rows),accounted_rows=len(events)+len(returns)+len(nonpurchases),
                observation_semantics='Weeks inside observed buyer span; zero means no recorded positive purchase; outside-supplier purchases unobserved',
                menu_resolution='PENDING_FROZEN_MENU_JOIN',capacity_and_stock_grid='PENDING_EXPLICIT_DECODER_CONFIGURATION',
                inference_ready=False)


def dry_run():
    rows=[dict(market='fixture',buyer='b',product='p',quantity_unit='bottles',date='2026-01-05',line_id='a',quantity=2.,posted_price=None,price_paid=9.),
          dict(market='fixture',buyer='b',product='p',quantity_unit='bottles',date='2026-01-19',line_id='b',quantity=3.,posted_price=4.,posted_price_provenance='posted'),
          dict(market='fixture',buyer='b',product='p',quantity_unit='bottles',date='2026-01-20',line_id='c',quantity=-1.,is_return=True,posted_price=None)]
    result=buyer_history(rows)
    assert result['recorded_purchase_quantities']==[[2.],[0.],[3.]]
    assert result['accounted_rows']==3 and len(result['return_events'])==1
    assert len(result['posted_price_observations'])==1
    return dict(status='PASS',scope='CPU observation-contract fixture only; not real-market inference or encoder recovery',history=result)


if __name__=='__main__':
    import json,time,pathlib
    start=time.perf_counter();result=dry_run();result['seconds']=time.perf_counter()-start
    destination=pathlib.Path(__file__).resolve().parents[1]/'results/p5/adapter_cpu_dry.json'
    destination.parent.mkdir(parents=True,exist_ok=True);destination.write_text(json.dumps(result,indent=2));print(json.dumps(result))

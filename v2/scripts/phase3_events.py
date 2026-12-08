"""Seasonality and horizon estimates, with the nuisance factors re-estimated in each draw."""
import csv
from collections import defaultdict
from datetime import date
import numpy as np
from phase3_stats import divide,interval


def read_rows(path):
    with path.open(encoding='utf-8',newline='') as source:return list(csv.DictReader(source))


def numeric(path):
    with path.open(encoding='utf-8') as source:
        header=source.readline();second=source.readline()
    if not second:return np.empty((0,len(header.strip().split(','))))
    return np.loadtxt(path,delimiter=',',skiprows=1,ndmin=2)


def monthly_arrays(season,post,weights,products):
    """Sparse weighted sums avoid a buyer × product × year × month dense tensor."""
    months=sorted(set(post[:,2].astype(int))) if len(post) else []
    result=np.full((len(weights),products,len(months)),np.nan)
    if not len(season) or not len(post):return result,months
    sb=season[:,0].astype(int);sp=season[:,1].astype(int);years=season[:,2].astype(int)
    sm=season[:,3].astype(int);sq=season[:,4];ny=int(years.max()-years.min()+1)
    sf=(sp*ny+years-years.min())*12+sm
    pb=post[:,0].astype(int);pp=post[:,1].astype(int);pq=post[:,3]
    month_ids={m:i for i,m in enumerate(months)}
    pf=pp*len(months)+np.array([month_ids[int(x)] for x in post[:,2]])
    for r,w in enumerate(weights):
        if r and r%100==0:print(f'Item-seasonality bootstrap {r}/{len(weights)-1}',flush=True)
        history=np.bincount(sf,weights=sq*w[sb],minlength=products*ny*12).reshape(products,ny,12)
        annual=history.sum(axis=2);valid=annual>0
        factors=divide(history,annual[:,:,None]/12)
        seasonal=divide(np.nansum(factors,axis=1),valid.sum(axis=1)[:,None])
        current=np.bincount(pf,weights=pq*w[pb],minlength=products*len(months)).reshape(products,len(months))
        result[r]=divide(current,seasonal[:,months])
    return result,months


def estimate_events(folder,weights_by_market):
    codes=read_rows(folder/'event_codes.csv');candidates=read_rows(folder/'event_candidates.csv')
    prices=read_rows(folder/'price_months.csv');controls=read_rows(folder/'stable_controls.csv')
    output=[];placebos=[];curves=[];fade=[];eligibility=[];individual={}
    for market in ('iowa','online_retail_ii'):
        members=[c for c in codes if c['market']==market]
        if not members:continue
        products=max(int(c['p']) for c in members)+1
        index={c['product']:int(c['p']) for c in members};category={c['product']:c['category'] for c in members}
        adjusted,months=monthly_arrays(numeric(folder/('season_'+market+'.csv')),numeric(folder/('post_'+market+'.csv')),
            weights_by_market[market],products)
        positions={month:i for i,month in enumerate(months)}
        quote={(r['product'],int(r['month'][5:7])-1):float(r['price']) for r in prices if r['market']==market}
        pool=[r for r in controls if r['market']==market]
        grouped=defaultdict(list)
        for event in [e for e in candidates if e['market']==market]:
            p=index[event['product']];m=int(event['event_month'][5:7])-1;kind=event['kind']
            direction='fake' if kind=='fake_date' else 'cut' if float(event['price_change'])<0 else 'rise'
            for horizon in (1,3,6,12):
                times=list(range(m,m+horizon));baseline=m-1
                reason=None
                if baseline not in positions or any(t not in positions for t in times):
                    reason='OUTSIDE_OBSERVED_PRICE_WINDOW'
                elif any((event['product'],t) not in quote for t in [baseline]+times):
                    reason='MISSING_PRODUCT_PRICE_MONTH'
                elif kind=='actual' and any(abs(quote[(event['product'],t)]-quote[(event['product'],m)])>.005 for t in times):
                    reason='OVERLAPPING_LATER_PRICE_CHANGE'
                if reason:
                    eligibility.append(dict(market=market,product=event['product'],date=event['event_month'],kind=kind,horizon=horizon,status=reason));continue
                target=divide(adjusted[:,p,[positions[t] for t in times]].mean(axis=1),adjusted[:,p,positions[baseline]])
                control_ids=[index[c['product']] for c in pool if c['category']==category[event['product']] and
                    c['product']!=event['product'] and (kind!='fake_date' or c['fake_control']=='true')]
                if not control_ids:
                    eligibility.append(dict(market=market,product=event['product'],date=event['event_month'],kind=kind,horizon=horizon,status='NO_INDEPENDENT_STABLE_PRICE_CONTROLS'));continue
                postmean=adjusted[:,control_ids][:,:,[positions[t] for t in times]].mean(axis=2)
                growth=divide(postmean,adjusted[:,control_ids,positions[baseline]])
                logs=np.full_like(growth,np.nan);np.log(growth,out=logs,where=growth>0)
                control_log=divide(np.nansum(logs,axis=1),np.isfinite(logs).sum(axis=1))
                target_log=np.full_like(target,np.nan);np.log(target,out=target_log,where=target>0)
                effect=target_log-control_log
                if not np.isfinite(effect[0]):
                    eligibility.append(dict(market=market,product=event['product'],date=event['event_month'],kind=kind,horizon=horizon,status='INSUFFICIENT_ITEM_SEASONAL_HISTORY'));continue
                grouped[(kind,direction,horizon)].append(effect)
                individual[(market,event['product'],event['event_month'],horizon)]=effect
                eligibility.append(dict(market=market,product=event['product'],date=event['event_month'],kind=kind,horizon=horizon,status='ESTIMATED'))
        for (kind,direction,horizon),values in grouped.items():
            matrix=np.array(values);draws=divide(np.nansum(matrix,axis=0),np.isfinite(matrix).sum(axis=0))
            draws=np.expm1(draws)
            row=dict(market=market,kind=kind,direction=direction,horizon=horizon,events=len(values),
                price_source='recorded_posted' if market=='iowa' else 'inferred_transaction_base_proxy',**interval(draws))
            output.append(row)
            if kind=='fake_date':placebos.append((f'fake_price_date_{market}_h{horizon}',draws))
        # Horizon fade is calculated on the same event cohort at both horizons.
        for direction in ('cut','rise'):
            pairs=[]
            for e in [e for e in candidates if e['market']==market and e['kind']=='actual' and
                      ('cut' if float(e['price_change'])<0 else 'rise')==direction]:
                a=individual.get((market,e['product'],e['event_month'],1));b=individual.get((market,e['product'],e['event_month'],3))
                if a is not None and b is not None:pairs.append((a,b))
            if pairs:
                a=np.array([p[0] for p in pairs]);b=np.array([p[1] for p in pairs])
                short=np.expm1(divide(np.nansum(a,axis=0),np.isfinite(a).sum(axis=0)))
                long=np.expm1(divide(np.nansum(b,axis=0),np.isfinite(b).sum(axis=0)))
                fade.append(dict(market=market,direction=direction,matched_events=len(pairs),
                    metric='purchase_response_fade_share_not_consumption_decomposition',**interval(1-divide(long,short))))
        # Temporary cuts: compare the actual return path, rather than imposing a spike/dip.
        temporary=[]
        for e in [e for e in candidates if e['market']==market and e['kind']=='actual' and float(e['price_change'])<0]:
            p=index[e['product']];m=int(e['event_month'][5:7])-1
            if (e['product'],m+1) not in quote or (e['product'],m-1) not in quote:continue
            if abs(quote[(e['product'],m+1)]-quote[(e['product'],m-1)])>.005:continue
            item=[]
            for h in (0,1,2):
                if m+h not in positions or m-1 not in positions:continue
                ids=[index[c['product']] for c in pool if c['category']==category[e['product']] and c['product']!=e['product']]
                if not ids:continue
                ratio=divide(adjusted[:,p,positions[m+h]],adjusted[:,p,positions[m-1]])
                cr=divide(adjusted[:,ids,positions[m+h]],adjusted[:,ids,positions[m-1]])
                logs=np.full_like(cr,np.nan);np.log(cr,out=logs,where=cr>0)
                effect=divide(ratio,np.exp(divide(np.nansum(logs,axis=1),np.isfinite(logs).sum(axis=1))))-1
                if np.isfinite(effect[0]):item.append((h,effect))
            temporary.append(item)
        for h in (0,1,2):
            values=[draws for item in temporary for offset,draws in item if offset==h]
            if values:
                matrix=np.array(values);draws=divide(np.nansum(matrix,axis=0),np.isfinite(matrix).sum(axis=0))
                curves.append(dict(market=market,offset=h,events=len(values),**interval(draws)))
    return dict(estimates=output,placebos=placebos,temporary=curves,fade=fade,eligibility=eligibility)

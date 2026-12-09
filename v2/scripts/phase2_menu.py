"""Robust differentiable step menus. NumPy runtime; no real buyer behaviour is fitted.

All-unit cost: q*(a - sum d_k 1[q>=b_k]). Incremental cost:
a*q - sum d_k max(q-b_k,0). Smooth sigmoid/softplus counterparts
train break locations; the exported menu is the exact, readable limit.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
from phase2_schedule import total_cost
from phase2_runtime import peak_mb


def weighted_median(x, w):
    order = np.argsort(x)
    return float(x[order[np.searchsorted(np.cumsum(w[order]), w.sum()/2)]])


def features(q, breaks, kind, temperature=0):
    if not len(breaks):
        return np.empty((len(q), 0))
    x = q[:, None]/np.asarray(breaks)[None, :]
    if kind == 'all_units':
        if not temperature:
            return (x >= 1).astype(float)
        return 1/(1+np.exp(-np.clip(np.log(x)/temperature, -50, 50)))
    if not temperature:
        return np.maximum(1-1/x, 0)
    return temperature*np.logaddexp(0, (x-1)/temperature)/x


def fit_levels(q, y, weights, resolution, breaks, kind, temperature=0):
    design = np.column_stack((np.ones(len(q)), features(q, breaks, kind, temperature)))
    beta = np.zeros(design.shape[1]); beta[0] = weighted_median(y, weights)
    scale = np.maximum(resolution, max(beta[0]*0.005, 1e-8))
    for _ in range(8):
        residual = (y-design@beta)/scale
        robust = weights/(1+(residual/2)**2)/scale**2
        root = np.sqrt(robust)
        fitted = np.linalg.lstsq(design*root[:, None], y*root, rcond=None)[0]
        # Discounts are nonnegative and asymptotic marginal prices remain positive.
        fitted[1:] = np.minimum(fitted[1:], 0)
        fitted[0] = np.sum(robust*(y-design[:, 1:]@fitted[1:]))/robust.sum()
        if -fitted[1:].sum() >= fitted[0]:
            fitted[1:] *= fitted[0]*(1-1e-6)/max(-fitted[1:].sum(), 1e-12)
        if np.max(np.abs(fitted-beta)) < max(1e-9, abs(beta[0])*1e-7):
            beta = fitted; break
        beta = fitted
    prediction = design@beta
    score = float(np.sum(weights*np.log1p(((y-prediction)/scale/2)**2))*2)
    # Each break has a location and a discount; the base is a separate parameter.
    score += (1+2*len(breaks))*math.log(max(weights.sum(), 2))
    return beta, prediction, score


def sharpen(q, y, w, resolution, breaks, kind):
    """Alternating robust level fits and analytic gradients of smooth break locations."""
    location = np.log(np.asarray(breaks, dtype=float))
    m = np.zeros_like(location); v = np.zeros_like(location); iteration = 0
    low, high = np.log(q.min()), np.log(q.max())
    for temperature in (0.25, 0.1, 0.03):
        for _ in range(8):
            b = np.exp(location)
            beta, pred, _ = fit_levels(q, y, w, resolution, b, kind, temperature)
            f = features(q, b, kind, temperature)
            if kind == 'all_units':
                derivative = -f*(1-f)/temperature
            else:
                x = q[:, None]/b
                sigmoid = 1/(1+np.exp(-np.clip((x-1)/temperature, -50, 50)))
                derivative = f-sigmoid
            scale = np.maximum(resolution, max(beta[0]*0.005, 1e-8))
            residual = (pred-y)/scale
            loss_derivative = 2*residual/(4+residual**2)/scale
            gradient = np.sum((w*loss_derivative)[:, None]*derivative*beta[None, 1:], axis=0)/w.sum()
            iteration += 1
            m = .9*m+.1*gradient; v = .999*v+.001*gradient**2
            location -= .03*(m/(1-.9**iteration))/(np.sqrt(v/(1-.999**iteration))+1e-8)
            location = np.sort(np.clip(location, low+1e-7, high))
    # Readable breakpoints on the observed orderable-quantity grid.
    grid = np.unique(q)
    return sorted(set(float(grid[np.argmin(np.abs(np.log(grid)-a))]) for a in location
                      if grid[np.argmin(np.abs(np.log(grid)-a))] > q.min()))


def explained(y, prediction, resolution, w, relative=.01):
    return float(w[np.abs(y-prediction) <= resolution+relative*np.abs(prediction)+1e-9].sum()/w.sum())


def temporally_separated_prices(cells,y,w,resolution):
    """A quantity gradient cannot identify tiers if its price levels live on separate dates."""
    if any(not r.get('first_date') or not r.get('last_date') for r in cells):
        return False
    clusters=[]
    for index in np.argsort(y):
        if not clusters or abs(y[index]-y[clusters[-1][0]])>resolution[index]+.01*y[clusters[-1][0]]:
            clusters.append([])
        clusters[-1].append(int(index))
    if len(clusters)<2:
        return False
    spans=sorted((min(cells[i]['first_date'] for i in group),max(cells[i]['last_date'] for i in group))
                 for group in clusters)
    return all(previous[1]<following[0] for previous,following in zip(spans,spans[1:]))


def fit_menu(cells, shared_breaks=()):
    q = np.array([float(r['q']) for r in cells])
    y = np.array([float(r['unit_price']) for r in cells])
    w = np.array([int(r['n']) for r in cells], dtype=float)
    resolution = np.array([float(r['price_resolution']) for r in cells])
    median = weighted_median(y,w)
    pred = np.full(len(y),median)
    flat = explained(y,pred,resolution,w)
    if flat>=.95:
        # A closed-form robust flat fit avoids iterative optimization on uniform menus.
        beta=np.array([median])
        scale=np.maximum(resolution,max(median*.005,1e-8))
        score=float(2*np.sum(w*np.log1p(((y-pred)/scale/2)**2))+math.log(max(w.sum(),2)))
    else:
        beta, pred, score = fit_levels(q, y, w, resolution, [], 'flat')
        flat = explained(y,pred,resolution,w)
    best = dict(model='flat', breaks=[], beta=beta, score=score, prediction=pred)
    # The agreed 95% explanation requirement is also a noise-resistant complexity rule.
    # Small remaining price anomalies do not manufacture a discount step.
    if flat < .95 and len(np.unique(q)) >= 3 and w.sum() > 5:
        candidates = sorted(set(float(x) for x in np.unique(q)[1:]) |
                            {float(x) for x in shared_breaks if q.min() < x <= q.max()})
        for kind in ('all_units','incremental'):
            selected = []; current_score = score
            while candidates:
                alternatives = []
                for candidate in candidates:
                    if candidate in selected:
                        continue
                    b = sorted(selected+[candidate])
                    # A schedule with as many parameters as quantity cells cannot identify a menu.
                    if 1+2*len(b) >= len(np.unique(q)):
                        continue
                    fitted, prediction, candidate_score = fit_levels(q,y,w,resolution,b,kind)
                    alternatives.append((candidate_score,b,fitted,prediction))
                if not alternatives:
                    break
                candidate_score,b,fitted,prediction = min(alternatives,key=lambda r:r[0])
                if candidate_score >= current_score:
                    break
                selected = b; current_score = candidate_score
                if candidate_score < best['score']:
                    best = dict(model=kind,breaks=b,beta=fitted,score=candidate_score,prediction=prediction)
                if explained(y,prediction,resolution,w)>=.95:
                    break
    if best['breaks']:
        smooth = sharpen(q,y,w,resolution,best['breaks'],best['model'])
        beta, prediction, score = fit_levels(q,y,w,resolution,smooth,best['model'])
        # Retain the better exact-limit fit along the sharpening path.
        if score <= best['score']:
            best.update(breaks=smooth,beta=beta,prediction=prediction,score=score)
    if cells[0]['market']=='amazon':
        # Packs are a finite choice set, not a continuous bulk tier with invented quantities.
        packs = []
        for size in np.unique(q):
            mask = q==size
            unit = weighted_median(y[mask],w[mask])
            packs.append(dict(quantity=float(size),cost=float(size*unit)))
        best['prediction'] = np.array([next(p['cost']/p['quantity'] for p in packs if p['quantity']==size) for size in q])
        best['model']='pack'; best['breaks']=[];best['beta']=np.array([0.])
    else:
        packs=[]
    fit_fraction=explained(y,best['prediction'],resolution,w)
    fit_5pct=explained(y,best['prediction'],resolution,w,.05)
    temporal_confound=best['model'] in ('all_units','incremental') and temporally_separated_prices(cells,y,w,resolution)
    resolved=fit_fraction>=.95 and not temporal_confound
    model=best['model'] if resolved else 'unresolved'
    reason='TEMPORAL_QUANTITY_CONFOUNDING' if temporal_confound else 'INSUFFICIENT_PRICE_EXPLANATION' if not resolved else 'IDENTIFIED_ON_OBSERVED_SUPPORT'
    return dict(model=model,candidate_model=best['model'],base_price=float(best['beta'][0]),breaks=best['breaks'],
                discounts=[float(-b) for b in best['beta'][1:]],packs=packs,
                explained_fraction=fit_fraction if resolved else 0.,candidate_explained_fraction=fit_fraction,
                explained_at_5pct=fit_5pct if resolved else 0.,candidate_explained_at_5pct=fit_5pct,
                flat_explained_fraction=flat,lines=int(w.sum()),q_min=float(q.min()),q_max=float(q.max()),
                price_cells=len(q),score=float(best['score']),
                status=reason if not resolved else 'INFERRED_TRANSACTION_SCHEDULE_NOT_INDEPENDENTLY_OBSERVED_POSTED_MENU')


def train_file(source, destination):
    start = time.perf_counter(); count=0; lines=0
    # Group-level breakpoint candidates are shared; product/month levels remain distinct.
    group_votes = {}
    with open(source,encoding='utf-8',newline='') as stream:
        for r in csv.DictReader(stream):
            key=(r['market'],r['product_group']);q=float(r['q'])
            votes=group_votes.setdefault(key,{})
            votes[q]=votes.get(q,0)+int(r['n'])
    # One most-supported packaging scale per group is a shared candidate, alongside
    # every observed within-menu quantity. This adds support, never removes a candidate.
    shared={k:[max(v,key=v.get)] for k,v in group_votes.items()}
    with open(source,encoding='utf-8',newline='') as stream, open(destination,'w',encoding='utf-8') as output:
        key=lambda r:(r['market'],r['product'],r['month'],r['menu_list'])
        for identity, group in itertools.groupby(csv.DictReader(stream),key):
            cells=list(group)
            menu=fit_menu(cells,shared.get((identity[0],cells[0]['product_group']),()))
            menu.update(zip(('market','product','month','menu_list'),identity))
            menu['schedule_key']=hashlib.md5('|'.join(identity).encode()).hexdigest()
            menu['shared_group_break_candidates']=shared.get((identity[0],cells[0]['product_group']),[])
            output.write(json.dumps(menu,allow_nan=False)+'\n');count+=1;lines+=menu['lines']
            if count%10000==0:
                print(json.dumps(dict(menus=count,lines=lines,seconds=round(time.perf_counter()-start,1))),flush=True)
    print(json.dumps(dict(menus=count,lines=lines,seconds=round(time.perf_counter()-start,1),peak_working_set_mb=peak_mb())),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source');parser.add_argument('destination')
    args=parser.parse_args();train_file(args.source,args.destination)

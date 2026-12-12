"""Owner-authorized CPU-only copies: timing, median calibration and capped40 updates.

No production launch, guard edit, or main-run dependency modification.
"""
import argparse
from collections import deque
import json
from pathlib import Path
import time
import numpy as np
import torch
import phase4_head4_full_objective as core
from phase4_background_budget import register
from phase4_conditioned_runout import single_conditions
from phase4_posterior_supervision import subset_histories,posterior_kl
from phase4_observed_history import query_logs,score_observations
from preflight_phase4_head4_full_objective import actor
from diagnose_phase4_fresh_recovery15000 import setup,sha
from prepare_phase4_generalisation import dump
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb

OUT=core.RUN/'followup_ABC/C2'
SEED=20270219
NORM_NAMES=('policy','matched_pair','posterior')


def batch(spec,rng,large=True):
    result=[]
    # 14 logical candidates per size:12 paired +2 singles for the large option.
    for j in (2,3):
        pool=[r for r in spec['training'] if r['products']==j];modes=['K_plus_0.5']*(4 if large else 1)+['usage_plus_0.5']*(2 if large else 1)
        parents=14-len(modes);selected=rng.choice(len(pool),parents,replace=False)
        records=[];selections=[];importance=[];pairs=[];identities=[]
        for position,index in enumerate(selected):
            row=pool[int(index)];g=core.grid(row['seed'],j);nu,nk=map(len,g['coordinates']);mode=modes[position] if position<len(modes) else 'single'
            if mode=='K_plus_0.5':
                u=int(rng.integers(nu));k=int(rng.integers(nk-1));ids=[u*nk+k,u*nk+k+1]
            elif mode=='usage_plus_0.5':
                u=int(rng.integers(nu-1));k=int(rng.integers(nk));ids=[u*nk+k,(u+1)*nk+k]
            else:ids=[int(rng.integers(len(g['records'])))]
            chosen=[g['records'][i] for i in ids];sampling=torch.stack([r['occupancy'] for r in chosen]).mean(0)
            state_ids=torch.tensor(rng.choice(len(sampling),32,p=sampling.numpy()),dtype=torch.long)
            if len(ids)==2:pairs.append((len(records),len(records)+1,mode))
            for ci,r in zip(ids,chosen):
                records.append(r);selections.append(state_ids);importance.append(r['occupancy'][state_ids]/sampling[state_ids])
                identities.append(dict(seed=row['seed'],products=j,candidate=ci,mode=mode,states=state_ids.tolist()))
        if len(records)!=14:raise RuntimeError('Pair expansion violated14 logical worlds')
        result.append(dict(products=j,records=records,selections=selections,importance=importance,pairs=pairs,identities=identities))
    return result


def groups(index,rng,j,histories):
    paths=sorted((k,v) for k,v in index.items() if int(k.split('_')[0])==j);n=1 if j==2 or histories==1 else 2
    chosen=rng.choice(len(paths),n,replace=False);counts=[histories//n+(i<histories%n) for i in range(n)];result=[]
    for i,count in zip(chosen,counts):
        raw=torch.load(paths[int(i)][1],map_location='cpu',weights_only=True,mmap=True)
        ids=rng.choice(8,int(count),replace=False).tolist();g=subset_histories(raw,ids);g['_history_ids']=ids
        for r in g['records']:single_conditions(r['world'])
        result.append(g)
    if sum(g['histories'] for g in result)!=histories:raise RuntimeError('Posterior history count mismatch')
    return result


def posterior(a,gs,j):
    a.zero_grad();total=0.;details=[];total_h=sum(g['histories'] for g in gs)
    for g in gs:
        leaves=[];values=[]
        for r in g['records']:
            with torch.no_grad():v=query_logs(a,r['world'],r['plan'],'cpu',4).detach()
            v.requires_grad_();leaves.append(v);values.append(score_observations(v,r['plan'],prefixes=(156,))[0])
        exact=torch.stack([r['exact'][156][0] for r in g['records']],-1).double();neural=torch.stack(values,-1)
        value,per=posterior_kl(exact,neural,g.get('inference_log_prior'))
        weight=(1. if j==2 else 2.)*g['histories']/total_h
        (value*weight).backward();total+=float(value.detach())*weight
        nu,nk=map(len,g['coordinates']);k=torch.tensor(g['coordinates'][1],dtype=torch.float64)
        prior_sd=float(k.std(correction=0));kcurve=torch.logsumexp(exact.detach().reshape(g['histories'],nu,nk),1)-np.log(nu)
        kp=kcurve.softmax(-1);mean=kp@k;sd=((kp*(k[None]-mean[:,None]).square()).sum(-1)).sqrt();cdf=kp.cumsum(-1)
        for hi,loss in enumerate(per.detach()):
            finite=kcurve[hi].isfinite();span=float(kcurve[hi,finite].max()-kcurve[hi,finite].min())
            interval=[float(k[(cdf[hi]>=q).long().argmax()]) for q in (.05,.95)]
            details.append(dict(seed=g['seed'],products=j,history=g['_history_ids'][hi],posterior_KL=float(loss),true_K=float(g['truth'][1]),
                exact_K_curve_range=span,exact_K_posterior_SD=float(sd[hi]),prior_K_SD=prior_sd,
                exact_SD_over_prior_SD=float(sd[hi])/prior_sd,exact_interval90=interval,exact_interval_width=interval[1]-interval[0],
                prior_span=float(k[-1]-k[0]),weighted_contribution=float(loss)*weight/g['histories']))
        for r,leaf in zip(g['records'],leaves):
            query_logs(a,r['world'],r['plan'],'cpu',4,gradient=leaf.grad)
    return core.snapshot(a),total,details


def compute(a,spec,index,step,histories):
    rng=np.random.default_rng(SEED+step);j=2 if step%2==0 else 3;tick=time.perf_counter()
    b=batch(spec,rng);policy_tick=time.perf_counter();components,loss=core.policy_components(a,b,'cpu',4)
    policy_seconds=time.perf_counter()-policy_tick;gs=groups(index,rng,j,histories);hist_tick=time.perf_counter()
    hg,hl,details=posterior(a,gs,j);components['posterior']=hg;loss['posterior']=hl
    return components,loss,dict(products=j,histories=histories,history_worlds=[g['seed'] for g in gs],
        policy_seconds=policy_seconds,posterior_seconds=time.perf_counter()-hist_tick,compute_seconds=time.perf_counter()-tick,
        policy_examples=896,logical_policy_worlds=28,posterior_details=details,
        policy_identities=[v for raw in b for v in raw['identities']])


def cosines(components):
    result={}
    for i,k in enumerate(NORM_NAMES):
        for other in NORM_NAMES[i+1:]:
            denom=core.norm(components[k])*core.norm(components[other]);dot=sum(float((a.double()*b.double()).sum()) for a,b in zip(components[k],components[other]))
            result[k+'__'+other]=dot/denom if denom>0 else None
    return result


def caps(norms,history):
    result={}
    for k,n in norms.items():
        med=float(np.median(history[k]));limit=5*med;factor=min(1.,limit/n) if n>0 else 1.
        result[k]=dict(raw_norm=n,running_median=med,raw_cap=limit,factor=factor,capped=factor<1.)
    return result


def dist(values):
    values=np.array(values,float)
    return dict(n=len(values),median=float(np.median(values)),P90=float(np.quantile(values,.9)),max=float(values.max()),min=float(values.min()))


def verify_sources(manifest):
    for name,h in manifest['sources'].items():
        if sha(core.ROOT/'scripts'/name)!=h:raise RuntimeError('C2 source changed during preflight: '+name)


def check(spec,index):
    rng=np.random.default_rng(SEED);b=batch(spec,rng)
    if [len(r['pairs']) for r in b]!=[6,6] or [len(r['records']) for r in b]!=[14,14]:raise RuntimeError('Larger pair option malformed')
    for n in (1,4,8):
        for j in (2,3):
            gs=groups(index,np.random.default_rng(SEED),j,n)
            if any(g['records'][0]['plan']['lookup'].shape[1]!=156 for g in gs):raise RuntimeError('History shortened')
    histories={k:deque([2.]*40,maxlen=50) for k in NORM_NAMES};c=caps(dict(policy=20.,matched_pair=2.,posterior=0.),histories)
    if c['policy']['factor']!=.5 or c['matched_pair']['factor']!=1. or c['posterior']['factor']!=1.:raise RuntimeError('Component cap incorrect')
    a=actor('cpu');tick=time.perf_counter();g,l=core.policy_components(a,b,'cpu',4)
    if not all(np.isfinite(core.norm(v)) for v in g.values()):raise RuntimeError('Nonfinite new-pair policy gradient')
    dump(OUT/'cpu_check.json',dict(status='PASS',policy_seconds=time.perf_counter()-tick,loss=l,raw_norms={k:core.norm(v) for k,v in g.items()},
        policy_examples=896,logical_worlds_per_size=14,pairs_per_size={'K':4,'usage':2},cap_unit_check='PASS',histories_validated=[1,4,8],production_changed=False))


def timings(spec,index):
    a=actor('cpu');rows=[]
    for repeat in range(5):
        for j in (2,3):
            for h in (1,4,8):
                file=OUT/f'timing_{j}_{h}_{repeat}.json'
                if file.exists():rows.append(json.loads(file.read_text()));continue
                step=20000+repeat*2+(j-2);rng=np.random.default_rng(SEED+step)
                update_start=time.perf_counter();start=update_start;b=batch(spec,rng);pg,pl=core.policy_components(a,b,'cpu',4);ps=time.perf_counter()-start
                hist_rng=np.random.default_rng(SEED+step+100000);gs=groups(index,hist_rng,j,h);start=time.perf_counter();hg,hl,d=posterior(a,gs,j);hs=time.perf_counter()-start
                # lr0 measures Adam's allocation/step work without moving the fixed
                # initializer used for the history-count comparison.
                opt=torch.optim.Adam(a.parameters(),lr=0.,betas=(.9,.999),eps=1e-8);tick=time.perf_counter()
                core.apply(a,opt,dict(**pg,posterior=hg),dict(policy=1.,matched_pair=1.,posterior=1.));opt_seconds=time.perf_counter()-tick
                row=dict(products=j,histories=h,repeat=repeat,seconds=time.perf_counter()-update_start,policy_seconds=ps,posterior_seconds=hs,
                    optimizer_seconds=opt_seconds,posterior_raw_norm=core.norm(hg),posterior_loss=hl,fixed_initializer=True)
                dump(file,row);rows.append(row);dump(OUT/'progress.json',dict(stage='TIMING',done=len(rows),total=30,last=row))
    summaries={f'J{j}_H{h}':dict(update_seconds=dist([r['seconds'] for r in rows if r['products']==j and r['histories']==h]),
        posterior_norm=dist([r['posterior_raw_norm'] for r in rows if r['products']==j and r['histories']==h])) for j in (2,3) for h in (1,4,8)}
    eligible=[h for h in (1,4,8) if all(summaries[f'J{j}_H{h}']['update_seconds']['max']<600 for j in (2,3))]
    if not eligible:
        dump(OUT/'timing_summary.json',dict(status='NO_HISTORY_COUNT_UNDER_TEN_MINUTES',summary=summaries));raise RuntimeError('Even one history exceeded CPU10minute budget; report before preflight')
    h=max(eligible)
    # Measure pair-share cost at equal14 logical worlds, same initializer, same seeds.
    pair_rows=[]
    for repeat in range(5):
        for large in (False,True):
            start=time.perf_counter();g,l=core.policy_components(a,batch(spec,np.random.default_rng(SEED+repeat),large),'cpu',4)
            pair_rows.append(dict(large=large,seconds=time.perf_counter()-start,loss=l))
    projected=80*max(summaries[f'J{j}_H{h}']['update_seconds']['median'] for j in (2,3))/3600
    value=dict(status='COMPLETE',chosen_histories=h,summary=summaries,pair_cost=pair_rows,
        projected_calibration_plus_preflight_hours=projected,projection_basis='80 times slower-size median; excludes pauses/load variation',guard_changed=False)
    dump(OUT/'timing_summary.json',value);return h


def calibration(spec,index,h):
    a=actor('cpu');rows=[]
    for step in range(40):
        path=OUT/f'calibration_{step:02d}.json'
        if path.exists():rows.append(json.loads(path.read_text()));continue
        g,loss,detail=compute(a,spec,index,step,h)
        row=dict(update=step+1,loss=loss,norms={k:core.norm(v) for k,v in g.items()},cosines=cosines(g),**detail)
        if not np.isfinite(list(row['norms'].values())).all():raise RuntimeError('Nonfinite calibration gradient')
        dump(path,row);rows.append(row);dump(OUT/'progress.json',dict(stage='CALIBRATION',done=len(rows),total=40,histories=h,last_seconds=detail['compute_seconds']))
    med={k:float(np.median([r['norms'][k] for r in rows])) for k in NORM_NAMES}
    if min(med.values())<=0:raise RuntimeError('A zero median cannot be equalized; no epsilon substitute')
    weights={k:med['policy']/med[k] for k in NORM_NAMES}
    dump(OUT/'weights.json',dict(status='FIXED',raw_medians=med,weights=weights,calibration_updates=40,optimizer_updates_during_calibration=0,
        checkpoint=15000,method='Medians across40 frozen-initializer batches; fixed before disposable preflight updates',histories=h))
    return rows,weights


def preflight(spec,index,h,cal,weights,manifest):
    a=actor('cpu');opt=torch.optim.Adam(a.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8)
    history={k:deque([r['norms'][k] for r in cal],maxlen=50) for k in NORM_NAMES};start=0;rows=[];resume=OUT/'latest_copy.pt'
    if resume.exists():
        s=torch.load(resume,map_location='cpu',weights_only=True)
        if s['sources']!=manifest['sources']:raise RuntimeError('C2 resume source mismatch')
        a.load_state_dict(s['state_dict']);opt.load_state_dict(s['optimizer']);torch.set_rng_state(s['torch_rng']);start=s['step'];rows=s['rows']
        history={k:deque(s['history'][k],maxlen=50) for k in NORM_NAMES}
    for step in range(start,40):
        verify_sources(manifest);g,loss,detail=compute(a,spec,index,1000+step,h);raw={k:core.norm(v) for k,v in g.items()}
        cap=caps(raw,history);cos=cosines(g)
        effective={k:weights[k]*cap[k]['factor'] for k in NORM_NAMES}
        core.apply(a,opt,g,effective)
        for k in NORM_NAMES:history[k].append(raw[k])
        row=dict(update=step+1,loss=loss,raw_norms=raw,weighted_pre_cap_norms={k:weights[k]*raw[k] for k in NORM_NAMES},
            weighted_norms={k:effective[k]*raw[k] for k in NORM_NAMES},caps=cap,cosines=cos,peak_CPU_MiB=peak_memory_mb(),**detail)
        dump(OUT/f'update_{step+1:02d}.json',row);rows.append(row)
        for k in NORM_NAMES:
            if cap[k]['capped']:
                with (OUT/'cap_events.jsonl').open('a') as f:f.write(json.dumps(dict(update=step+1,component=k,**cap[k]))+'\n')
        save_torch(resume,dict(state_dict=a.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),step=step+1,rows=rows,
            history={k:list(v) for k,v in history.items()},sources=manifest['sources'],weights=weights,training_authorized=False))
        dump(OUT/'progress.json',dict(stage='DISPOSABLE_CPU_PREFLIGHT',done=step+1,total=40,histories=h,last_seconds=detail['compute_seconds']))
    top=sorted([dict(update=r['update'],**d) for r in rows for d in r['posterior_details']],key=lambda x:x['posterior_KL'],reverse=True)[:10]
    summary={k:dict(raw=dist([r['raw_norms'][k] for r in rows]),weighted_before_cap=dist([r['weighted_pre_cap_norms'][k] for r in rows]),
        weighted_after_cap=dist([r['weighted_norms'][k] for r in rows]),cap_frequency=sum(r['caps'][k]['capped'] for r in rows)/len(rows)) for k in NORM_NAMES}
    dump(OUT/'cpu_preflight.json',dict(status='COMPLETE',updates=40,histories_per_selected_basket_size=h,components=summary,
        cosine_distributions={k:dist([r['cosines'][k] for r in rows if r['cosines'][k] is not None]) for k in rows[0]['cosines']},
        top10_posterior_losses=top,time_seconds=dist([r['compute_seconds'] for r in rows]),weights=weights,
        main_training_changed=False,full_objective_training_started=False,global_clip=False,
        exact_uncertainty_note='Exact K curve range, SD/priorSD and90interval width are supplied per history. Broad exact posteriors do not excuse a neural mismatch.'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('check','run'),required=True);args=p.parse_args();setup();register('C2_cpu_preflight');OUT.mkdir(parents=True,exist_ok=True)
    spec=json.loads((core.DATA/'inventory.json').read_text());index=json.loads((core.RUN/'aligned_training_tv/full_history_index.json').read_text())
    if args.stage=='check':check(spec,index);return
    if json.loads((OUT/'cpu_check.json').read_text())['status']!='PASS':raise RuntimeError('C2 CPU check required')
    manifest=dict(checkpoint=15000,checkpoint_sha256=sha(core.RUN/'checkpoints/step_015000.pt'),seed=SEED,
        history_timing_repeats_per_size_and_count=5,calibration_updates=40,preflight_updates=40,
        median_window=50,cap_multiple=5,cap_before_weighting=True,global_clip=False,policy_worlds=28,states_per_world=32,
        history_schedule='AlternatingJ2/J3; totalH histories in selected size. J2one world; J3two worlds splitH ifH>=2, one world ifH1; J3aggregateweight2x',
        sources={s:sha(core.ROOT/'scripts'/s) for s in ('preflight_phase4_C2_balanced.py','phase4_head4_full_objective.py','phase4_posterior_supervision.py','phase4_observed_history.py')})
    path=OUT/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise RuntimeError('C2 manifest changed')
    dump(path,manifest)
    timing=OUT/'timing_summary.json'
    h=json.loads(timing.read_text())['chosen_histories'] if timing.exists() else timings(spec,index)
    estimate=json.loads(timing.read_text())['projected_calibration_plus_preflight_hours']
    if estimate>24 and not (OUT/'runtime_reported.json').exists():
        dump(OUT/'progress.json',dict(stage='REPORT_RUNTIME_BEFORE_CONTINUING',projected_hours=estimate,histories=h));return
    cal,weights=calibration(spec,index,h);preflight(spec,index,h,cal,weights,manifest)


if __name__=='__main__':main()

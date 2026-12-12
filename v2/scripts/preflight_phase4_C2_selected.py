"""Forty CPU copy updates AFTER measured grouping/additive-pair choices.

No training launch mode. The old sweep and sources remain immutable.
"""
from collections import deque
import argparse
import json
import time
import numpy as np
import torch
import measure_phase4_C2_grouping as added
import preflight_phase4_C2_balanced as old
import phase4_head4_full_objective as core
from phase4_background_budget import register
from preflight_phase4_head4_full_objective import actor
from diagnose_phase4_fresh_recovery15000 import setup,sha
from prepare_phase4_generalisation import dump
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb
from phase4_pause_timing import PauseTimer,corrected_added_summary

OUT=added.OUT/'selected_preflight'
SEED=20270405


def choose_settings():
    timing=corrected_added_summary(added.OUT);ps=timing['policy'];hs=timing['histories'];settings={}
    for j in (2,3):
        variance=json.loads((added.OUT/f'variance_components_J{j}.json').read_text());selected=None;feasible=[]
        for h in (8,4):
            evidence=variance['predictions'][str(h)];preferred=evidence['preferred_grouping']
            if preferred is None:continue
            for pair in ('additive','replacement','small'):
                pmax=max(r['seconds'] for r in ps if r['variant']==pair)
                hmax=max(r['seconds'] for r in hs if r['products']==j and r['histories']==h and r['grouping']==preferred)
                if pmax+hmax<600:
                    selected=dict(histories=h,grouping=preferred,pair_variant=pair,estimated_max_seconds=pmax+hmax,
                        variance_evidence=evidence);break
            if selected:break
        if selected is None:
            # Only use the higher-variance grouping when every preferred
            # grouping exceeds the ten-minute budget. No silent tie choice.
            for h in (8,4):
                e=variance['predictions'][str(h)];preferred=e['preferred_grouping']
                if preferred is None:continue
                other='one_world' if preferred=='distinct_worlds' else 'distinct_worlds'
                for pair in ('additive','replacement','small'):
                    cost=max(r['seconds'] for r in ps if r['variant']==pair)+max(r['seconds'] for r in hs if r['products']==j and r['histories']==h and r['grouping']==other)
                    if cost<600:
                        feasible.append(dict(histories=h,grouping=other,pair_variant=pair,estimated_max_seconds=cost,
                            variance_evidence=e,higher_variance_due_to_runtime=True));break
            if feasible:selected=feasible[0]
        settings[str(j)]=selected
    value=dict(status='CHOSEN_PENDING_COMBINED_CHECK' if all(settings.values()) else 'NO_CLEAR_FEASIBLE_CHOICE',settings=settings,
        decision_rule='TryH8 thenH4, large-pool unbiased variance-components preference first, additive pairs thenreplacement then small if budget requires; higher-variance grouping only if preferred groupings all exceed600s',
        variance_estimator='Unbiased balanced random-effects B/W; bootstrap is diagnostic only',
        variance_component_SHA256={str(j):sha(added.OUT/f'variance_components_J{j}.json') for j in (2,3)},
        source_measurement_SHA256=sha(added.OUT/'timing_summary_active.json'),raw_measurement_SHA256=sha(added.OUT/'timing_summary.json'))
    dump(OUT/'choices.json',value);return value


def select_groups(index,rng,j,choice):
    pool=sorted((key,path) for key,path in index.items() if int(key.split('_')[0])==j)
    count=choice['histories'] if choice['grouping']=='distinct_worlds' else 1
    chosen=rng.choice(len(pool),count,replace=False);groups=[]
    for i in chosen:
        key,path=pool[int(i)];ids=[int(rng.integers(8))] if count>1 else rng.choice(8,choice['histories'],replace=False).tolist()
        groups.append(added.group(dict(path=path),ids))
    return groups


def compute(a,spec,index,step,settings):
    j=2+step%2;choice=settings[str(j)];rng=np.random.default_rng(SEED+step);timer=PauseTimer()
    master=added.master_batch(spec,rng)
    # Each basket size keeps its own selected policy variant on EVERY update;
    # the alternating history size must not change the policy batch contract.
    b=[added.variant(master,settings[str(jj)]['pair_variant'])[jj-2] for jj in (2,3)]
    g,l=core.policy_components(a,b,'cpu',4);groups=select_groups(index,rng,j,choice);pg,pl,details=old.posterior(a,groups,j)
    g['posterior']=pg;l['posterior']=pl
    timing=timer.finish()
    return g,l,dict(products=j,choice=choice,history_worlds=[x['seed'] for x in groups],posterior_details=details,
        policy_examples=sum(len(x['records'])*32 for x in b),distinct_policy_worlds_per_size=[len({i['seed'] for i in x['identities']}) for x in b],
        compute_seconds=timing['active_wall_seconds'],pause_timing=timing,batch_seed=SEED+step,numpy_rng_end=rng.bit_generator.state)


def cap_journal(rows):
    # Derive events only from committed optimizer updates. Atomic rebuilding
    # prevents either duplicate or missing events after a checkpoint-boundary
    # power loss; at most120 short events are rewritten.
    path=OUT/'cap_events.jsonl';temp=path.with_suffix('.pending')
    with temp.open('w') as f:
        for row in rows:
            for key,event in row['caps'].items():
                if event['capped']:f.write(json.dumps(dict(update=row['update'],component=key,**event))+'\n')
    temp.replace(path)


def report(rows,weights,settings):
    values={k:dict(raw=old.dist([r['raw_norms'][k] for r in rows]),weighted_before_cap=old.dist([r['weighted_before_cap'][k] for r in rows]),
        weighted_after_cap=old.dist([r['weighted_after_cap'][k] for r in rows]),cap_count=sum(r['caps'][k]['capped'] for r in rows),
        cap_frequency=float(np.mean([r['caps'][k]['capped'] for r in rows]))) for k in old.NORM_NAMES}
    top=sorted([dict(update=r['update'],**v) for r in rows for v in r['posterior_details']],key=lambda x:x['posterior_KL'],reverse=True)[:10]
    value=dict(status='COMPLETE',updates=40,weights=weights,settings=settings,components=values,top10_posterior_losses=top,
        cosine_distributions={key:old.dist([r['cosines'][key] for r in rows if r['cosines'][key] is not None]) for key in rows[0]['cosines']},
        time_seconds=old.dist([r['compute_seconds'] for r in rows]),global_clip=False,production_training_started=False,
        identification_note='Assess exact posterior SD/priorSD and interval width for each listed history; exact uncertainty never excuses neural mismatch.')
    dump(OUT/'cpu_preflight.json',value)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('check','run','all'),required=True);args=p.parse_args();setup();register('C2_updated_preflight');OUT.mkdir(parents=True,exist_ok=True)
    if not (added.OUT/'old_sweep_boundary.json').exists():raise RuntimeError('Existing sweep must finish and handoff before changed preflight')
    choices=choose_settings()
    if choices['status']=='NO_CLEAR_FEASIBLE_CHOICE':return
    settings=choices['settings'];spec=json.loads((core.DATA/'inventory.json').read_text());index=json.loads((core.RUN/'aligned_training_tv/full_history_index.json').read_text())
    manifest=dict(checkpoint=15000,checkpoint_sha256=sha(core.RUN/'checkpoints/step_015000.pt'),settings=settings,
        calibration_batches=40,preflight_updates=40,seed=SEED,window=50,cap=5,production_training_authorized=False,
        sources={s:sha(core.ROOT/'scripts'/s) for s in ('preflight_phase4_C2_selected.py','phase4_pause_timing.py','phase4_gradient_variance_components.py','measure_phase4_C2_grouping.py','preflight_phase4_C2_balanced.py','phase4_head4_full_objective.py')})
    path=OUT/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise RuntimeError('Selected CPU preflight source/settings changed')
    dump(path,manifest)
    if args.stage in ('check','all'):
        a=actor('cpu');trials=[]
        for j in (2,3):
            g,l,d=compute(a,spec,index,j-2,settings);trials.append(dict(loss=l,raw_norms={k:core.norm(v) for k,v in g.items()},**d))
        if max(x['compute_seconds'] for x in trials)>=600:
            dump(OUT/'cpu_check.json',dict(status='CPU_TEN_MINUTE_LIMIT_EXCEEDED',trials=trials));return
        dump(OUT/'cpu_check.json',dict(status='PASS',trials=trials,optimizer_movement=False))
        if args.stage=='check':return
    check=json.loads((OUT/'cpu_check.json').read_text())
    if check['status']!='PASS':raise RuntimeError('Selected full combined CPU check must pass before40update copy')
    cal=[];a=actor('cpu')
    for step in range(40):
        file=OUT/f'calibration_{step:02d}.json'
        if file.exists():cal.append(json.loads(file.read_text()));continue
        g,l,d=compute(a,spec,index,100+step,settings);norms={k:core.norm(v) for k,v in g.items()}
        if not np.isfinite(list(norms.values())).all():raise RuntimeError('Nonfinite calibration gradient')
        row=dict(batch=step+1,norms=norms,loss=l,cosines=old.cosines(g),**d);dump(file,row);cal.append(row)
        dump(OUT/'progress.json',dict(stage='CALIBRATION',done=len(cal),total=40))
    median={k:float(np.median([r['norms'][k] for r in cal])) for k in old.NORM_NAMES}
    if min(median.values())<=0:raise RuntimeError('Cannot equalize zero median')
    weights={k:median['policy']/median[k] for k in old.NORM_NAMES};dump(OUT/'weights.json',dict(weights=weights,raw_medians=median,frozen=True,calibration_batches=40))
    a=actor('cpu');opt=torch.optim.Adam(a.parameters(),lr=1e-3,betas=(.9,.999),eps=1e-8);history={k:deque([r['norms'][k] for r in cal],maxlen=50) for k in old.NORM_NAMES};rows=[];start=0
    checkpoint=OUT/'latest_copy.pt'
    if checkpoint.exists():
        s=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if s['manifest']!=manifest:raise RuntimeError('Selected preflight checkpoint source mismatch')
        a.load_state_dict(s['state_dict']);opt.load_state_dict(s['optimizer']);torch.set_rng_state(s['torch_rng']);rows=s['rows'];start=s['step'];history={k:deque(v,maxlen=50) for k,v in s['history'].items()}
    cap_journal(rows)
    for step in range(start,40):
        for name,h in manifest['sources'].items():
            if sha(core.ROOT/'scripts'/name)!=h:raise RuntimeError('Preflight source guard failed')
        g,l,d=compute(a,spec,index,1000+step,settings);norms={k:core.norm(v) for k,v in g.items()};caps=old.caps(norms,history);cos=old.cosines(g)
        factors={k:weights[k]*caps[k]['factor'] for k in old.NORM_NAMES};core.apply(a,opt,g,factors)
        for k,n in norms.items():history[k].append(n)
        row=dict(update=step+1,loss=l,raw_norms=norms,weighted_before_cap={k:weights[k]*norms[k] for k in old.NORM_NAMES},
            weighted_after_cap={k:factors[k]*norms[k] for k in old.NORM_NAMES},caps=caps,cosines=cos,peak_CPU_MiB=peak_memory_mb(),**d)
        rows.append(row);dump(OUT/f'update_{step+1:02d}.json',row)
        save_torch(checkpoint,dict(state_dict=a.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),numpy_rng_end=d['numpy_rng_end'],
            next_batch_seed=SEED+1000+step+1,scheduler=None,rows=rows,step=step+1,history={k:list(v) for k,v in history.items()},manifest=manifest))
        cap_journal(rows)
        dump(OUT/'progress.json',dict(stage='DISPOSABLE_CPU_PREFLIGHT',done=step+1,total=40))
    report(rows,weights,settings)


if __name__=='__main__':main()

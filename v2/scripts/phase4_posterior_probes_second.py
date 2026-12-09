"""Pinned8 worlds x2 horizons x2 basket sizes, identical at every checkpoint.

Original156 worlds were seen before the warm-start200 checkpoint. The52 cohort
was seen in the previous revised run, not necessarily by a new run checkpoint;
the manifest states that distinction rather than calling unseen data seen.
"""
import argparse,hashlib,json,time
import numpy as np
import torch
import phase4_runtime as rt
from train_phase4_extended_runout import cohort,TRAIN_SEED,SELECTION_SEED
from phase4_stream_pool import paths_for
from phase4_runout_second import RunoutSecondPolicy as RunoutProductPolicy
from phase4_posterior_supervision import history_posterior_loss

OUT=rt.OUT/'posterior_kl_second_runout'


@torch.no_grad()
def verified_warm_baseline(actor, device, chunk=32):
    """Reuse the checkpoint200 baseline only after four pinned-world checks.

    Check all recorded numerical metrics, not just aggregate K displacement.
    The original baseline is immutable; later probes still evaluate all40 worlds.
    """
    start=time.perf_counter()
    identity=json.loads((OUT/'warm_identity.json').read_text())
    source=rt.OUT/'posterior_kl_history/probes/step_000200.json'
    reference=json.loads(source.read_text());checks=[]
    atol,rtol=1e-7,1e-6
    def compare(a,b,path=''):
        if isinstance(b,dict):
            return [v for k in b for v in compare(a[k],b[k],path+'.'+k)]
        if isinstance(b,list):
            if len(a)!=len(b):return [dict(metric=path,reason='length mismatch')]
            return [v for i,(x,y) in enumerate(zip(a,b)) for v in compare(x,y,path+f'[{i}]')]
        if isinstance(b,(float,int)) and not isinstance(b,bool):
            if not np.isclose(a,b,atol=atol,rtol=rtol,equal_nan=False):
                return [dict(metric=path,actual=a,reference=b,absolute_error=abs(a-b))]
            return []
        return [] if a==b else [dict(metric=path,actual=a,reference=b)]
    eligible=identity['status']=='PASS' and identity['max_log_probability_difference']<1e-12
    if eligible:
        for j in (2,3):
            for mode in ('original156','heldout156'):
                row=next(r for r in reference['worlds'] if r['products']==j and r['cohort']==mode)
                g=cohort(row['seed'],j,4 if mode=='original156' else 8,'cpu',
                         'training_history' if mode=='original156' else 'selection')
                _,detail=history_posterior_loss(actor,g,device,chunk=chunk,metrics=True)
                expected={k:v for k,v in row.items() if k not in ('products','cohort','seed')}
                differences=compare(detail,expected)
                checks.append(dict(products=j,cohort=mode,seed=row['seed'],histories=g['histories'],
                                   passed=not differences,differences=differences,metrics=detail))
                rt.dump(OUT/'baseline_reuse_progress.json',dict(worlds_done=len(checks),worlds_total=4))
    reused=eligible and len(checks)==4 and all(c['passed'] for c in checks)
    audit=dict(reused=reused,source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               warm_identity=identity,absolute_tolerance=atol,relative_tolerance=rtol,checks=checks,
               check_seconds=time.perf_counter()-start,
               reason='Four pinned worlds match saved checkpoint200 metrics' if reused else
                      'Warm identity or four-world metric equivalence failed; full baseline required')
    rt.dump(OUT/'baseline_reuse.json',audit)
    if not reused:
        print('Baseline reuse failed: '+json.dumps(audit),flush=True)
        result=evaluate(actor,device,200,chunk)
    else:
        result=dict(reference,baseline_reuse=audit)
        rt.dump(OUT/'probes/step_000200.json',result)
    # Subsequent probes still have40 worlds. Never project their cost using
    # just the four-world check duration. This is a labelled conservative estimate.
    result['full_probe_estimate_seconds']=max(reference['seconds'],audit['check_seconds']*10) if reused else result['seconds']
    return result


def probe_groups():
    for j in (2,3):
        for i in range(8):
            seed=TRAIN_SEED+100000+(i//4)*1000+j*100+i%4
            yield j,'original156',cohort(seed,j,4,'cpu','training_history')
        source=rt.OUT/'runout_history_v2/training_losses.jsonl';seeds=[]
        for line in source.read_text().splitlines():
            r=json.loads(line)
            if r['history_products']!=j:continue
            for seed in r['history_diagnostics'].get('history_seeds',[r['history_seed']]):
                if seed not in seeds:seeds.append(seed)
        # Read small manifests to locate the fixed worlds; never retain the
        # entire set of previously seen tensor caches while searching.
        available={json.loads(path.with_name('manifest.json').read_text())['spec']['seed']:path for path in paths_for(j)}
        chosen=[seed for seed in seeds if seed in available][:8]
        if len(chosen)!=8:raise RuntimeError('Eight previously seen52 worlds unavailable.')
        for seed in chosen:
            yield j,'revised52',torch.load(available[seed],weights_only=True,map_location='cpu')
        for index in (0,1,2,15):
            yield j,'heldout156',cohort(SELECTION_SEED+j*100+index,j,8,'cpu','selection')


@torch.no_grad()
def evaluate(actor,device,step,chunk=32):
    start=time.perf_counter();rows=[]
    for j,mode,g in probe_groups():
        _,d=history_posterior_loss(actor,g,device,chunk=chunk,metrics=True)
        rows.append(dict(products=j,cohort=mode,seed=g['seed'],**d))
        rt.dump(OUT/'probe_progress.json',dict(step=step,worlds_done=len(rows),worlds_total=40,seconds=time.perf_counter()-start))
    summary=[]
    for j in (2,3):
        for mode in ('original156','revised52','heldout156'):
            subset=[r for r in rows if r['products']==j and r['cohort']==mode]
            summary.append(dict(products=j,cohort=mode,worlds=len(subset),history_loss=float(np.mean([r['history_loss'] for r in subset])),
                posterior_kl=float(np.mean([r['posterior_kl'] for r in subset])),
                mean_K_rms_displacement=float(np.mean([r['recovery']['rms_displacement'][1] for r in subset])),
                signed_K_displacement=float(np.mean([r['recovery']['signed_neural_minus_exact'][1] for r in subset])),
                signed_K_min=min(r['recovery']['signed_neural_minus_exact'][1] for r in subset),
                signed_K_max=max(r['recovery']['signed_neural_minus_exact'][1] for r in subset),
                coverage90=float(np.mean([r['recovery']['neural_coverage90'][1] for r in subset]))))
    canary=next(r for r in rows if r['seed']==1740946)
    result=dict(step=step,canary_bias=canary['recovery']['signed_neural_minus_exact'][1],summary=summary,worlds=rows,seconds=time.perf_counter()-start,
        scope='Fixed original156 previously seen before200; revised52 seen by previous run; exposure in new run logged separately. No final worlds.',
        loss_definition='Terminal joint posterior KL, uniform parameter prior;156 uniform stock prior;52 candidate stationary stock prior.')
    rt.dump(OUT/'probes'/f'step_{step:06d}.json',result)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--device',default='cpu');args=ap.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    state=torch.load(args.checkpoint,weights_only=True,map_location=args.device)
    actor=RunoutProductPolicy(state['width']).to(args.device);actor.load_state_dict(state['state_dict'])
    result=evaluate(actor,args.device,state['step']);print(json.dumps(result['summary']),flush=True)


if __name__=='__main__':main()

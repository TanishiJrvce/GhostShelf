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

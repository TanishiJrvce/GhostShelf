"""Full156 histories for the SAME economic worlds as the stationary52 cache.

Reuses complete menus/independent values, solves the exact joint policy, then
simulates fresh full histories from the uniform starting-stock inference prior.
Does not stitch stationary windows or substitute their different initial prior.
"""
import argparse,hashlib,json,time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_stream_pool import paths_for
from phase4_batched_history_targets import batched_control
from phase4_complete_world import prepare_complete
from phase4_observed_history import compile_observations,score_observations
from phase4_window_history import score_windows
from phase4_history_data import reference_from_record,primitive_cache
from calibrate_phase4_downstream import histories
from phase4_io import save_torch

OUT=rt.OUT/'posterior_kl_history'


def cache_path(source):
    # Source tensor is immutable; actor/objective changes do not invalidate data.
    spec=dict(window_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),version=1,weeks=156,histories=8,
        initial_prior='uniform',sources={n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in
        ('build_phase4_full_history_cache.py','phase4_batched_history_targets.py','phase4_observed_history.py','phase4_complete_world.py')})
    digest=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:20]
    return rt.DATA/'history_full_posterior_v1'/digest/'data.pt',spec


@torch.no_grad()
def build(source):
    path,spec=cache_path(source)
    if path.exists():
        manifest=json.loads(path.with_name('manifest.json').read_text())
        if manifest['status']!='COMPLETE' or manifest['spec']!=spec:raise RuntimeError('Full history cache provenance mismatch.')
        return path
    start=time.perf_counter();old=torch.load(source,weights_only=True,map_location='cpu');records=[]
    for first in range(0,len(old['records']),2):
        group=old['records'][first:first+2];models=[prepare_complete(r['world']) for r in group]
        targets,_=batched_control(models)
        for saved,m,(policy,logs) in zip(group,models,targets):
            w=saved['world'];j=old['products'];columns=torch.nonzero(m['valid'].any((0,1)),as_tuple=False)[:,0];actions=m['actions'][columns]
            quantities=torch.stack([w['quantities'][0,k,actions[:,k]] for k in range(j)],-1)
            transition=w['transition'][0].double();transition=transition/transition.sum(-1,keepdim=True)
            record=dict(world=w,inventory=m['inventory'],physical_quantities=quantities,next_indices=m['next'][:,columns],
                transition=transition,teacher=policy[:,:,columns],teacher_logs=logs[:,:,columns])
            # Replay old exact targets to verify reused menu/economic path.
            plan=saved['plan'];stocks=plan['query_stock'];ids=(stocks[:,None,:]==m['inventory'][None,:,:]).all(-1).long().argmax(-1)
            match=(quantities[None,:,:]==plan['query_quantities'][:,None,:]).all(-1)
            query=torch.logsumexp(record['teacher_logs'][plan['query_price'],ids].masked_fill(~match,-torch.inf),-1)
            replay=score_windows(query,plan)[52][0];expected=saved['exact'][52][0]
            finite=torch.isfinite(expected)
            if not torch.equal(finite,torch.isfinite(replay)) or (finite.any() and float((replay[finite]-expected[finite]).abs().max())>1e-5):
                raise RuntimeError('Exact-policy replay disagrees with existing52 target; no silent target substitution.')
            records.append(record)
    truth=old['truth'];index=old['coordinates'][0].index(truth[0])*old['grid'][1]+old['coordinates'][1].index(truth[1])
    q,p,_=histories(reference_from_record(records[index]),records[index]['teacher'].numpy(),8,156,old['seed']+800000)
    rows=[]
    for r in records:
        plan,scores=compile_observations(r,q,p)
        rows.append(dict(world=r['world'],plan=plan,exact=score_observations(scores,plan)[1]))
    result={k:old[k] for k in ('grid','coordinates','truth','seed','products')}
    result.update(records=rows,histories=8,window_weeks=156,initial_prior='Uniform over candidate stock grid, identical to selection inference',
        inference_log_prior=torch.full((len(rows),),-np.log(len(rows)),dtype=torch.float64),source_window_sha256=spec['window_sha256'])
    save_torch(path,primitive_cache(result));rt.dump(path.with_name('manifest.json'),dict(status='COMPLETE',spec=spec,seconds=time.perf_counter()-start))
    return path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worlds',type=int,default=128);ap.add_argument('--dry-run',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1);start=time.perf_counter();done={2:0,3:0}
    if not args.dry_run:
        check=json.loads((OUT/'full_cache_cpu.json').read_text())
        if check['status']!='PASS':raise RuntimeError('Run representative full-cache CPU dry run first.')
    for i in range(1 if args.dry_run else args.worlds):
        for j in (2,3):
            p=build(paths_for(j)[i]);done[j]+=1
            rt.dump(OUT/'full_cache_progress.json',dict(status='RUNNING',worlds_done=done,last_cache=str(p.relative_to(rt.ROOT)),seconds=time.perf_counter()-start))
    rt.dump(OUT/('full_cache_cpu.json' if args.dry_run else 'full_cache_progress.json'),dict(status='PASS' if args.dry_run else 'COMPLETE',worlds_done=done,seconds=time.perf_counter()-start))


if __name__=='__main__':main()

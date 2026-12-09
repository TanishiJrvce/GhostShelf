"""Recheck the selected TRAINED weights before opening final recovery worlds."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
import phase4_runtime as rt
from phase4_runout_product import RunoutProductPolicy
from phase4_history_training import actor_log_table
from phase4_history_data import reference_from_record
from phase4_observed_history import compact_group,query_logs,score_observations
from verify_phase4_speed_precision import fixtures,log_forward
from calibrate_phase4_downstream import posterior


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=ap.parse_args();torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    manifest=rt.OUT/'extended_runout_history/train_manifest.json'
    if args.device=='cuda' and json.loads(manifest.read_text(encoding='utf-8-sig'))['status']=='RUNNING':
        raise RuntimeError('Do not run a second GPU verification concurrently with training.')
    path=Path(args.checkpoint);digest=hashlib.sha256(path.read_bytes()).hexdigest()
    saved=torch.load(path,weights_only=True,map_location=args.device)
    if saved['version']!=RunoutProductPolicy.version:raise ValueError('Use the selected extended-runout checkpoint.')
    actor=RunoutProductPolicy(saved['width']).to(args.device);actor.load_state_dict(saved['state_dict']);actor.eval();rows=[]
    for g in fixtures():
        compact=compact_group(g);reference=[];fast=[]
        for r,c in zip(g['records'],compact['records']):
            full=actor_log_table(actor,r,args.device,32).reshape_as(r['teacher_logs']).cpu().numpy()
            reference.append(log_forward(reference_from_record(r),full,g['quantities'].numpy(),g['prices'].numpy()))
            score,_=score_observations(query_logs(actor,r['world'],c['plan'],args.device,32),c['plan']);fast.append(score.cpu().numpy())
        e=np.stack(reference,1);q=np.stack(fast,1);finite=np.isfinite(e)
        if not np.array_equal(finite,np.isfinite(q)):raise RuntimeError('Selected weights change optimized likelihood support.')
        error=float(abs(e[finite]-q[finite]).max());indices=e.argmax(1)
        relative=float(abs(((e-e[np.arange(len(e)),indices,None])-(q-q[np.arange(len(q)),indices,None]))[finite]).max())
        candidates=[(c,k) for c in g['coordinates'][0] for k in g['coordinates'][1]]
        ep=posterior(e,candidates,np.asarray(g['truth']));np_=posterior(q,candidates,np.asarray(g['truth']))
        means=float(abs(ep['mean']-np_['mean']).max());intervals=bool(np.array_equal(ep['low'],np_['low']) and np.array_equal(ep['high'],np_['high']))
        peaks=bool(np.array_equal(e.argmax(1),q.argmax(1)));tolerance=1e-8 if args.device=='cpu' else 1e-4
        if max(error,relative)>tolerance or means>1e-5 or not intervals or not peaks:
            raise RuntimeError('Selected-checkpoint precision verification failed: '+str((error,relative,means,intervals,peaks)))
        rows.append(dict(products=g['products'],max_loglikelihood_error=error,max_relative_curve_error=relative,
                         max_parameter_mean_error=means,intervals_identical=intervals,peaks_identical=peaks))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise RuntimeError('Checkpoint changed during verification; use an immutable snapshot.')
    result=dict(status='PASS',checkpoint=str(path),checkpoint_sha256=digest,device=args.device,chunk=32,checks=rows,
                scope='Selected-weight precision only; does not use or certify final recovery worlds.')
    rt.dump(rt.OUT/'extended_runout_history'/('selected_precision_'+args.device+'.json'),result);print(result,flush=True)


if __name__=='__main__':main()

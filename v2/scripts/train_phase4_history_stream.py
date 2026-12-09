"""Controlled fresh-world history training for both preserved actor families.

Same exact targets, histories, state draws and update counts. Selection uses
paired parameter recovery on separate worlds, not training fit or action TV.
This objective-only stream deliberately precedes representation changes.
"""
import argparse,hashlib,itertools,json,time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_history_data import paired_pool,history_group,primitive_cache
from phase4_history_training import policy_update,history_objective
from phase4_sequential_actor import SequentialTripPolicy
from phase4_history_runout_base import RunoutPolicy
from phase4_io import save_torch
from calibrate_phase4_downstream import posterior
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'history_stream_v1'


def source_hashes():
    names=('train_phase4_history_stream.py','phase4_history_data.py','phase4_history_training.py','phase4_history_paths.py',
           'phase4_history_objective.py','phase4_stationary.py','phase4_sequential_actor.py','phase4_history_runout_base.py',
           'phase4_complete_world.py','phase4_menu_economics.py','phase4_joint.py','phase4_joint_value.py',
           'phase4_train_joint_value.py','phase4_energy_actor.py','phase4_worlds.py','phase4_scenarios.py')
    return {n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in names}


def dataset(args,block,selection=False):
    code=source_hashes();seed=(640631 if selection else 450631+block*1000)
    fingerprint=dict(seed=seed,selection=selection,pairs=args.pairs,history_groups=args.history_groups,paths=args.paths,source=code)
    digest=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()[:12]
    folder=rt.DATA/'history_training/stream'/digest;cache=folder/'data.pt'
    if cache.exists():return torch.load(cache,weights_only=True,map_location='cpu')
    progress=dict(status='GENERATING',selection=selection,block=block,seed=seed,completed_history_worlds=0)
    rt.dump(OUT/'data_progress.json',progress)
    groups=[]
    for j in (2,3):
        count=2 if selection else args.history_groups
        for i in range(count):
            progress.update(products=j,history_world=i);rt.dump(OUT/'data_progress.json',progress)
            groups.append(history_group(seed+100000+j*100+i,j,args.device,paths=8 if selection else args.paths))
            progress.update(completed_history_worlds=len(groups));rt.dump(OUT/'data_progress.json',progress)
    progress.update(phase='Generating paired policy pool' if not selection else 'Saving selection worlds');rt.dump(OUT/'data_progress.json',progress)
    data=dict(groups=groups,pool=None if selection else paired_pool(args.pairs,seed,args.device),fingerprint=fingerprint)
    save_torch(cache,primitive_cache(data));rt.dump(folder/'manifest.json',dict(status='COMPLETE',fingerprint=fingerprint))
    progress.update(status='COMPLETE',cache=str(cache.relative_to(rt.ROOT)));rt.dump(OUT/'data_progress.json',progress)
    return torch.load(cache,weights_only=True,map_location='cpu')


@torch.no_grad()
def select(actor,data,device):
    rows=[];ranking=[]
    for group in data['groups']:
        metrics,e,n=history_objective(actor,group,device)
        candidates=list(itertools.product(*group['coordinates']));truth=np.asarray(group['truth'])
        ep=posterior(e.numpy(),candidates,truth);np_=posterior(n.numpy(),candidates,truth)
        mse_e=((ep['mean']-truth)**2).mean(0);mse_n=((np_['mean']-truth)**2).mean(0)
        shift=np.sqrt(((np_['mean']-ep['mean'])**2).mean(0))
        spans=np.array([max(v)-min(v) for v in group['coordinates']])
        ranking.extend((shift/spans).tolist())
        fractional=[float((b-a)/a) if a>1e-12 else None for a,b in zip(mse_e,mse_n)]
        rows.append(dict(seed=group['seed'],products=group['products'],truth=truth.tolist(),
            signed_neural_minus_exact=(np_['mean']-ep['mean']).mean(0).tolist(),rms_displacement=shift.tolist(),
            exact_mse=mse_e.tolist(),neural_mse=mse_n.tolist(),absolute_added_mse=(mse_n-mse_e).tolist(),fractional_added_mse=fractional,
            exact_coverage90=ep['coverage'].mean(0).tolist(),neural_coverage90=np_['coverage'].mean(0).tolist(),
            exact_interval_width=(ep['high']-ep['low']).mean(0).tolist(),neural_interval_width=(np_['high']-np_['low']).mean(0).tolist(),
            history_loss=metrics['history_loss']))
    return dict(selection_rms_displacement_in_grid_spans=float(np.mean(ranking)),worlds=rows,
                note='Separate selection worlds, not final recovery. Coarse consumption grid cannot establish continuous recovery.')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',choices=['cpu','cuda'],default='cuda');ap.add_argument('--blocks',type=int,default=2)
    ap.add_argument('--updates',type=int,default=50);ap.add_argument('--pairs',type=int,default=16);ap.add_argument('--history-groups',type=int,default=1)
    ap.add_argument('--paths',type=int,default=4);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    if args.pairs<14:raise ValueError('Need 14 distinct source pairs per size for actual 32-world updates.')
    torch.set_num_threads(1);code=source_hashes();start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    for stage in ('cpu','cuda') if args.device=='cuda' else ('cpu',):
        preflight=json.loads((rt.OUT/'history_training'/('stream_'+stage+'_32.json')).read_text())
        if preflight['status']!='PASS' or preflight.get('states_per_world',0)<32:
            raise RuntimeError('Pass the actual 32-world/32-state '+stage+' check first.')
        if any(code[k]!=v for k,v in preflight['source_sha256'].items()):raise RuntimeError('Preflight source hashes changed.')
    if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
    if (OUT/'latest.pt').exists() and not args.resume:raise RuntimeError('Use --resume or preserve this stream under a revision before restarting.')
    actors={};optimizers={};best={};warm={}
    for name,cls in (('runout',RunoutPolicy),('sequential',SequentialTripPolicy)):
        path=rt.OUT/'history_training/warm_start'/(name+'.pt');saved=torch.load(path,weights_only=True,map_location=args.device)
        actor=cls(saved['width']).to(args.device);actor.load_state_dict(saved['state_dict']);actors[name]=actor
        optimizers[name]=torch.optim.Adam(actor.parameters(),lr=1e-4);best[name]=float('inf');warm[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    rng=np.random.default_rng(540631);step=0;history=[]
    configuration={k:v for k,v in vars(args).items() if k not in ('resume','blocks')}
    if args.resume:
        saved=torch.load(OUT/'latest.pt',weights_only=True,map_location=args.device)
        if saved['source']!=code or saved['configuration']!=configuration:raise RuntimeError('Resume source/configuration changed.')
        step=saved['step'];best=saved['best'];rng.bit_generator.state=saved['rng_state'];history=json.loads((OUT/'history.json').read_text())
        for name in actors:actors[name].load_state_dict(saved['actors'][name]);optimizers[name].load_state_dict(saved['optimizers'][name])
    manifest=dict(status='RUNNING',configuration=configuration,source=code,initial_step=step,decoder_frozen=False,final_worlds_used=False,
        warm_start_sha256=warm,representation_changes=False,scope='Objective-only fresh-world stream; not the complete updated representation/response test suite.')
    rt.dump(OUT/'manifest.json',manifest)
    try:
        selection=dataset(args,0,True)
        if step==0:
            for name,actor in actors.items():
                score=select(actor,selection,args.device);best[name]=score['selection_rms_displacement_in_grid_spans']
                history.append(dict(step=0,actor=name,selection=score))
                save_torch(OUT/(name+'_best.pt'),dict(state_dict=actor.state_dict(),width=actor.width,version=actor.version,
                    step=0,source=code,selection=score,decoder_frozen=False))
            rt.dump(OUT/'history.json',history)
        for block in range(step//args.updates,args.blocks):
            data=dataset(args,block);groups=data['groups']
            for local in range(step%args.updates if block==step//args.updates else 0,args.updates):
                step=block*args.updates+local+1;draw_seed=int(rng.integers(2**31));group=groups[(step-1)%len(groups)]
                rows=[]
                for name,actor in actors.items():
                    opt=optimizers[name];opt.zero_grad();metrics=policy_update(actor,data['pool'],np.random.default_rng(draw_seed),args.device)
                    h,_,_=history_objective(actor,group,args.device,backward=True)
                    if any(not bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite stream gradient.')
                    torch.nn.utils.clip_grad_norm_(actor.parameters(),10);opt.step();rows.append(dict(actor=name,policy=metrics,history=h['history_loss']))
                if step%25==0 or local==args.updates-1:
                    for row in rows:
                        name=row['actor'];score=select(actors[name],selection,args.device)
                        row.update(step=step,block=block,selection=score,seconds=time.perf_counter()-start);history.append(row)
                        criterion=score['selection_rms_displacement_in_grid_spans']
                        if criterion<best[name]:
                            best[name]=criterion;save_torch(OUT/(name+'_best.pt'),dict(state_dict=actors[name].state_dict(),width=actors[name].width,
                                version=actors[name].version,step=step,source=code,selection=score,decoder_frozen=False))
                    save_torch(OUT/'latest.pt',dict(actors={k:a.state_dict() for k,a in actors.items()},
                        optimizers={k:o.state_dict() for k,o in optimizers.items()},rng_state=rng.bit_generator.state,step=step,best=best,
                        source=code,configuration=configuration))
                    rt.dump(OUT/'history.json',history);manifest.update(step=step);rt.dump(OUT/'manifest.json',manifest)
                    print(json.dumps(dict(step=step,selection=best,seconds=time.perf_counter()-start)),flush=True)
        manifest.update(status='COMPLETE',step=step,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
        if args.device=='cuda':manifest.update(peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2)
    except BaseException as error:manifest.update(status='FAILED',error=str(error));raise
    finally:rt.dump(OUT/'manifest.json',manifest)


if __name__=='__main__':main()

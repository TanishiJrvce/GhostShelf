"""Extended runout, simulation-only history training and >=32-world selection.

The saved sequential actor is preserved as a final comparator, never trained.
Target cache fingerprints contain data/physics/query compilation, not actor
or optimizer code. Each cohort is saved independently for interrupted runs.
"""
import argparse,hashlib,inspect,json,time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_history_data import paired_pool,history_group,primitive_cache
from phase4_observed_history import compact_group,compile_observations,score_observations
from phase4_runout_supervision import history_loss,policy_loss,inference_metrics,summarize
from phase4_runout_product import RunoutProductPolicy
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb
from phase4_window_history import window_loss
from build_phase4_window_cache import load_window, build_one, BASE_SEED
from phase4_stream_pool import available,draw
from phase4_runout_monotone import monotone_loss

OUT=rt.OUT/'runout_history_v2'
SELECTION_SEED=1740631
TRAIN_SEED=1450631
FINAL_SEED=2740631


def hashes():
    names=('phase4_stream_pool.py','phase4_runout_monotone.py','build_phase4_window_cache_two.py','train_phase4_runout_history_v2.py','phase4_window_history.py','phase4_batched_history_targets.py','build_phase4_window_cache.py','phase4_runout_supervision.py','phase4_runout_product.py','phase4_observed_history.py',
        'phase4_history_objective.py','phase4_history_batches.py','phase4_history_data.py','phase4_history_runout_base.py','phase4_logbeliefs.py',
        'phase4_history_paths.py','phase4_stationary.py','phase4_complete_world.py','phase4_menu_economics.py',
        'phase4_joint.py','phase4_joint_value.py','phase4_train_joint_value.py','phase4_worlds.py','phase4_scenarios.py')
    return {n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in names}


def data_hashes():
    names=('phase4_history_data.py','phase4_stationary.py','phase4_complete_world.py','phase4_menu_economics.py','phase2_schedule.py',
           'phase4_joint.py','phase4_joint_value.py','phase4_train_joint_value.py','phase4_worlds.py','phase4_scenarios.py','phase4_single.py')
    result={n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in names}
    result['query_compilation']=hashlib.sha256((inspect.getsource(compile_observations)+inspect.getsource(score_observations)+inspect.getsource(compact_group)).encode()).hexdigest()
    return result


def cohort(seed,j,paths,device,role,compact=False):
    spec=dict(seed=seed,products=j,paths=paths,role=role,compact=compact,source=data_hashes())
    digest=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    folder=rt.DATA/'extended_runout_history'/role/digest;cache=folder/'data.pt'
    if cache.exists():return torch.load(cache,weights_only=True,map_location='cpu')
    progress=dict(status='GENERATING',role=role,seed=seed,products=j,paths=paths)
    rt.dump(OUT/'data_progress.json',progress)
    group=compact_group(history_group(seed,j,device,paths,compact))
    save_torch(cache,primitive_cache(group));rt.dump(folder/'manifest.json',dict(status='COMPLETE',spec=spec))
    progress.update(status='COMPLETE',cache=str(cache.relative_to(rt.ROOT)));rt.dump(OUT/'data_progress.json',progress)
    return torch.load(cache,weights_only=True,map_location='cpu')


def pool(block,count,device):
    spec=dict(seed=TRAIN_SEED+block*1000,pairs_per_size=count,source=data_hashes())
    digest=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    folder=rt.DATA/'extended_runout_history/policy'/digest;cache=folder/'data.pt'
    if cache.exists():return torch.load(cache,weights_only=True,map_location='cpu')
    rt.dump(OUT/'data_progress.json',dict(status='GENERATING',role='training_policy',block=block,seed=spec['seed']))
    data=paired_pool(count,spec['seed'],device);save_torch(cache,primitive_cache(data))
    rt.dump(folder/'manifest.json',dict(status='COMPLETE',spec=spec));return torch.load(cache,weights_only=True,map_location='cpu')


@torch.no_grad()
def selection(actor,args,step):
    rows=[]
    for j in (2,3):
        for index in range(args.selection_worlds//2):
            group=cohort(SELECTION_SEED+j*100+index,j,args.selection_histories,args.device,'selection')
            metrics,e,n=history_loss(actor,group,args.device,chunk=args.chunk)
            row=inference_metrics(e,n,group);row['history_diagnostics']=metrics;rows.append(row)
            rt.dump(OUT/'selection_progress.json',dict(status='RUNNING',step=step,worlds_done=len(rows),worlds_total=args.selection_worlds))
    result=summarize(rows);result.update(selection_worlds=args.selection_worlds,histories_per_world=args.selection_histories,
        step=step,role='CHECKPOINT_SELECTION_NOT_FINAL_CALIBRATION')
    rt.dump(OUT/'selection'/f'step_{step:06d}.json',result)
    rt.dump(OUT/'selection_progress.json',dict(status='COMPLETE',step=step,worlds_done=len(rows),worlds_total=args.selection_worlds))
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['cpu','probe','train'],required=True)
    ap.add_argument('--steps',type=int,default=2000);ap.add_argument('--block-steps',type=int,default=100)
    ap.add_argument('--pairs',type=int,default=32);ap.add_argument('--history-groups',type=int,default=4)
    ap.add_argument('--paths',type=int,default=4);ap.add_argument('--chunk',type=int,default=32)
    ap.add_argument('--selection-worlds',type=int,default=32);ap.add_argument('--selection-histories',type=int,default=8)
    ap.add_argument('--evaluate-every',type=int,default=200);ap.add_argument('--resume',action='store_true')
    ap.add_argument('--initialize-from',required=True)
    ap.add_argument('--history-worlds',type=int,default=128)
    ap.add_argument('--history-weight3',type=float,default=2.)
    ap.add_argument('--history3-worlds-per-update',type=int,default=2)
    ap.add_argument('--refresh-every',type=int,default=400)
    args=ap.parse_args()
    if args.history_worlds<128 or args.refresh_every<1 or args.history_weight3<=0 or args.history3_worlds_per_update<1:
        raise ValueError('Require >=128 cached history worlds and positive refresh interval/history weight.')
    if args.selection_worlds<32 or args.selection_worlds%2 or args.selection_histories<8:
        raise ValueError('Checkpoint selection requires >=32 balanced worlds and >=8 histories each.')
    if args.pairs<14:raise ValueError('Need 14 source pairs per size for distinct 32-world updates.')
    args.device='cpu' if args.stage=='cpu' else 'cuda'
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.manual_seed(410127)
    start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);source=hashes()
    if args.stage=='train':
        from verify_phase4_speed_precision import sources as precision_sources
        for backend in ('cpu','cuda'):
            precision=json.loads((rt.OUT/'precision_verification'/(backend+'.json')).read_text())
            if precision['status']!='PASS' or precision['source']!=precision_sources() or precision['chunk']!=args.chunk:
                raise RuntimeError('Pass the current precision verification with the chosen microbatch before training.')
    if args.stage!='cpu':
        check=json.loads((OUT/'cpu.json').read_text())
        if check['status']!='PASS' or check['source']!=source or check.get('chunk')!=args.chunk:
            raise RuntimeError('Pass the current CPU history-training workload with the chosen microbatch first.')
        torch.cuda.reset_peak_memory_stats()
    warm=rt.ROOT/args.initialize_from;saved=torch.load(warm,weights_only=True,map_location=args.device)
    actor=RunoutProductPolicy(saved['width']).to(args.device);missing=actor.load_state_dict(saved['state_dict'],strict=False)
    if missing.unexpected_keys or any(not k.startswith('phi.') for k in missing.missing_keys):raise RuntimeError('Unexpected warm-start incompatibility.')
    optimizer=torch.optim.Adam(actor.parameters(),lr=1e-4);rng=np.random.default_rng(420127)
    config={k:v for k,v in vars(args).items() if k not in ('stage','steps','resume')};step=int(saved['step']);best=None;history=[]
    window_start_step=step
    optimizer.load_state_dict(saved['optimizer']);rng.bit_generator.state=saved['rng_state']
    if args.resume:
        checkpoint=torch.load(OUT/'latest.pt',weights_only=True,map_location=args.device)
        if checkpoint['source']!=source or checkpoint['configuration']!=config:raise RuntimeError('Resume source/configuration changed; preserve this revision.')
        actor.load_state_dict(checkpoint['state_dict']);optimizer.load_state_dict(checkpoint['optimizer'])
        rng.bit_generator.state=checkpoint['rng_state'];step=checkpoint['step'];best=checkpoint['best']
        history=json.loads((OUT/'history.json').read_text())
    elif args.stage=='train' and (OUT/'latest.pt').exists():raise RuntimeError('Use --resume to preserve the saved run.')
    manifest=dict(status='RUNNING',source=source,configuration=config,initial_step=step,requested_steps=args.steps,
        model=actor.version,warm_start_sha256=hashlib.sha256(warm.read_bytes()).hexdigest(),decoder_frozen=False,
        sequential_training=False,final_worlds_used=False,selection_seed=SELECTION_SEED,training_seed=TRAIN_SEED,final_seed_reserved=FINAL_SEED)
    rt.dump(OUT/(args.stage+'_manifest.json'),manifest)
    try:
        if args.stage in ('cpu','probe'):
            # Reuse exactly the previously verified numerical targets, not an
            # unsafe pickle or a regenerated easy fixture.
            old=json.loads((rt.OUT/'history_training/stream_cpu_32.json').read_text())
            data=torch.load(rt.ROOT/old['cache'],weights_only=True,map_location='cpu')
            groups=[compact_group(g) for g in data['groups'] if g['products']==2];optimizer.zero_grad()
            metrics=policy_loss(actor,data['pool'],np.random.default_rng(430127),args.device,states=8 if args.stage=='cpu' else 32,chunk=args.chunk)
            histories=[]
            for g in groups:
                h,_,_=history_loss(actor,g,args.device,True,args.chunk);histories.append(h['history_loss'])
            for index in range(args.history3_worlds_per_update):
                _,h=window_loss(actor,load_window(index),args.device,True,args.chunk,args.history_weight3/args.history3_worlds_per_update)
                histories.append(h['history_loss'])
            response=monotone_loss(actor,data['pool'],np.random.default_rng(430128),args.device,args.chunk)
            if any(not bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite extended-runout gradient.')
            torch.nn.utils.clip_grad_norm_(actor.parameters(),10);optimizer.step()
            if args.device=='cuda':torch.cuda.synchronize()
            result=dict(status='PASS',source=source,chunk=args.chunk,policy=metrics,history_losses=histories,
                seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),scope='Preflight correctness/resources only, not trained accuracy.')
            if args.device=='cuda':result.update(peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2,
                                                peak_gpu_reserved_mb=torch.cuda.max_memory_reserved()/1024**2)
            rt.dump(OUT/(args.stage+'.json'),result);manifest.update(status='COMPLETE');print(result,flush=True)
        else:
            probe=json.loads((OUT/'probe.json').read_text())
            if probe['status']!='PASS' or probe['source']!=source or probe.get('chunk')!=args.chunk:raise RuntimeError('Pass the current measured GPU history probe first.')
            def save(step):
                state=dict(state_dict=actor.state_dict(),optimizer=optimizer.state_dict(),rng_state=rng.bit_generator.state,
                    step=step,width=actor.width,version=actor.version,best=best,source=source,configuration=config)
                # Keep future resume files tensor/primitive only, including selection metadata.
                state=primitive_cache(state)
                save_torch(OUT/'latest.pt',state)
                save_torch(OUT/'checkpoints'/f'step_{step:06d}.pt',state)
                return state
            if not args.resume:
                assert len(available())>=args.history3_worlds_per_update, 'Need complete cached worlds'
                score=json.loads((rt.OUT/'extended_runout_history/selection'/f'step_{step:06d}.json').read_text());best=(not score['primary_gate_passed'],score['fidelity_score'])
                state=save(step);state['selection']=primitive_cache(score);save_torch(OUT/'best.pt',state)
                history.append(dict(step=step,selection=score,migration='Preserved model/Adam/RNG; three-product stationary windows and history weight changed'))
                rt.dump(OUT/'history.json',history)
            loaded_block=None;data=None;groups=None
            loaded_refresh=0
            def three_updates(t):
                g=args.history_groups
                return (t//(2*g))*g+max(0,t%(2*g)-g)
            for current in range(step+1,args.steps+1):
                block=(current-1)//args.block_steps
                if loaded_block!=block:
                    groups=[cohort(TRAIN_SEED+100000+block*1000+j*100+i,j,args.paths,args.device,'training_history')
                            for j in (2,) for i in range(args.history_groups)]
                    data=pool(block,args.pairs,args.device);loaded_block=block
                optimizer.zero_grad();draw_seed=int(rng.integers(2**31));slot=(current-1)%(2*args.history_groups)
                metrics=policy_loss(actor,data,np.random.default_rng(draw_seed),args.device,chunk=args.chunk)
                if slot<args.history_groups:
                    if available(2):
                        group=draw(rng,1,2)[0]
                        _,h=window_loss(actor,group,args.device,True,args.chunk)
                    else:
                        group=groups[slot]
                        h,_,_=history_loss(actor,group,args.device,True,args.chunk)
                    history_products=2;history_weight=1.
                else:
                    details=[];history_seeds=[]
                    for group in draw(rng,args.history3_worlds_per_update):
                        _,detail=window_loss(actor,group,args.device,True,args.chunk,args.history_weight3/args.history3_worlds_per_update)
                        details.append(detail);history_seeds.append(group['seed'])
                    h=dict(history_loss=float(np.mean([d['history_loss'] for d in details])),world_details=details,history_seeds=history_seeds,pool_size=len(available()))
                    history_products=3;history_weight=args.history_weight3
                response=monotone_loss(actor,data,rng,args.device,args.chunk) if current%25==0 else None
                if any(not bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite extended-runout training gradient.')
                torch.nn.utils.clip_grad_norm_(actor.parameters(),10);optimizer.step()
                progress=dict(status='RUNNING',step=current,block=block,policy=metrics,history=h['history_loss'],
                    history_products=history_products,history_weight=history_weight,history_seed=group['seed'],
                    history_diagnostics=h,response=response,seconds=time.perf_counter()-start)
                rt.dump(OUT/'progress.json',progress)
                with (OUT/'training_losses.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(progress,allow_nan=False)+'\n')
                if current%25==0:save(current)
                if current%args.evaluate_every==0 or current==args.steps:
                    score=selection(actor,args,current);rank=(not score['primary_gate_passed'],score['fidelity_score'])
                    history.append(dict(step=current,policy=metrics,history=h,selection=score,seconds=time.perf_counter()-start))
                    if rank<tuple(best):best=rank;state=save(current);state['selection']=primitive_cache(score);save_torch(OUT/'best.pt',state)
                    else:save(current)
                    rt.dump(OUT/'history.json',history);print(json.dumps(dict(step=current,best=best,seconds=time.perf_counter()-start)),flush=True)
                manifest.update(step=current);rt.dump(OUT/'train_manifest.json',manifest)
            manifest.update(status='COMPLETE',step=args.steps,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),
                peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2,final_calibration_pending=True)
    except BaseException as error:manifest.update(status='FAILED',error=str(error));raise
    finally:rt.dump(OUT/(args.stage+'_manifest.json'),manifest)


if __name__=='__main__':main()

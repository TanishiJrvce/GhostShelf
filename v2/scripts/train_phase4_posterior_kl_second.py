"""Objective-only revision, warm start200, exact terminal posterior supervision.

All history training uses full156 histories with the inference stock prior.
History minibatches are reduced before their duration. Every25 updates the
same32 fixed probes run synchronously, so the100-update stop cannot be missed.
"""
import argparse,hashlib,json,time
from copy import deepcopy
from functools import lru_cache
import numpy as np
import torch
import phase4_runtime as rt
import train_phase4_extended_runout as base
from phase4_runout_second import RunoutSecondPolicy as RunoutProductPolicy
from phase4_runout_supervision import policy_loss as old_policy_loss
from phase4_posterior_policy import policy_loss_logged
from phase4_posterior_supervision import posterior_kl,history_posterior_loss,subset_histories
from phase4_posterior_probes_second import evaluate,verified_warm_baseline
from phase4_stream_pool import paths_for
from build_phase4_full_history_cache import cache_path
from phase4_runout_monotone import monotone_loss
from phase4_history_data import primitive_cache
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'posterior_kl_second_runout'
WARM=rt.OUT/'extended_runout_history/checkpoints/resume_step_000200.pt'


def sources():
    names=('train_phase4_posterior_kl_second.py','phase4_posterior_policy.py','phase4_posterior_supervision.py','phase4_posterior_probes_second.py','phase4_runout_second.py','build_phase4_full_history_cache.py',
        'phase4_runout_monotone.py','phase4_stream_pool.py','build_phase4_window_cache.py','build_phase4_window_cache_two.py')
    return dict(base.hashes(),**{n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in names})


def gradients(actor):return {n:p.grad.detach().clone() for n,p in actor.named_parameters() if p.grad is not None}


def gradient_metrics(actor,before):
    after=gradients(actor);vectors={k:[] for k in ('G','phi','shared')}
    for n,v in after.items():
        key='G' if n.startswith('head.') else ('phi' if n.startswith('phi.') else 'shared')
        vectors[key].append((v-before.get(n,torch.zeros_like(v))).double().flatten())
    result={k:float(torch.cat(v).norm()) if v else 0. for k,v in vectors.items()}
    result['all']=float(sum(v*v for v in result.values())**.5)
    return result


@lru_cache(maxsize=2)
def full_paths(j):
    # Hash immutable source caches once, not256 tensor files per update.
    return tuple(cache_path(source)[0] for source in paths_for(j))


def available_full(j):
    return [path for path in full_paths(j) if path.exists()]


def draw_history(rng,j,full,histories):
    paths=available_full(j) if full else list(paths_for(j))
    count=1 if j==2 else 2
    if len(paths)<count:raise RuntimeError('History cache not ready; fail explicitly without reducing world diversity.')
    groups=[]
    for i in rng.choice(len(paths),count,replace=False):
        g=torch.load(paths[int(i)],weights_only=True,map_location='cpu')
        # Same world weight regardless of the histories used to estimate it.
        indices=rng.choice(g['histories'],min(histories,g['histories']),replace=False)
        groups.append(subset_histories(g,indices))
    return groups


def save(actor,optimizer,rng,step,config,best,exposures):
    state=primitive_cache(dict(state_dict=actor.state_dict(),optimizer=optimizer.state_dict(),rng_state=rng.bit_generator.state,
        torch_rng_state=torch.get_rng_state(),cuda_rng_states=torch.cuda.get_rng_state_all() if next(actor.parameters()).is_cuda else [],
        step=step,width=actor.width,version=actor.version,best=best,source=sources(),configuration=config,exposures=exposures))
    save_torch(OUT/'latest.pt',state);save_torch(OUT/f'checkpoints/step_{step:06d}.pt',state)
    return state


def analytic_check():
    e=torch.tensor([[0.,-1.,-torch.inf],[2.,1.,0.]],dtype=torch.float64)
    q=torch.tensor([[.2,-.8,-torch.inf],[2.,.5,-.1]],dtype=torch.float64,requires_grad=True)
    prior=torch.tensor([.2,.5,.3],dtype=torch.float64).log()
    loss,_=posterior_kl(e,q,prior);g=torch.autograd.grad(loss,q)[0]
    target=(torch.softmax(q+prior,-1)-torch.softmax(e+prior,-1))/2
    if float((g-target).abs().max().detach())>1e-12:raise RuntimeError('Posterior KL analytic gradient mismatch.')
    exact,_=posterior_kl(e,e,prior)
    offset,_=posterior_kl(e,q.detach()+torch.tensor([[100.],[-100.]]),prior)
    if abs(float(exact))>1e-12 or abs(float(offset-loss.detach()))>1e-12:raise RuntimeError('Posterior KL identity/offset invariance failed.')
    return dict(gradient_max_error=float((g-target).abs().max().detach()),self_kl=float(exact),offset_error=abs(float(offset-loss.detach())))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('cpu','probe','train'),required=True)
    ap.add_argument('--steps',type=int,default=400);ap.add_argument('--chunk',type=int,default=32)
    ap.add_argument('--history-paths',type=int,default=1);ap.add_argument('--resume',action='store_true')
    args=ap.parse_args();device='cpu' if args.stage=='cpu' else 'cuda'
    if args.history_paths<1:raise ValueError('Nonempty history minibatches required.')
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.manual_seed(410127)
    base.OUT=OUT;OUT.mkdir(parents=True,exist_ok=True);source=sources();start=time.perf_counter()
    config=dict(chunk=args.chunk,history_paths=args.history_paths,history_weight3=2.,full_fraction=1.0,policy_worlds=32,
        optimizer_warm_start='optimizer reset at warm start',matched_worlds=8,objective='terminal_joint_posterior_kl_only',architecture='second_runout_product',selection_worlds=32,selection_histories=8)
    if args.stage!='cpu':
        identity=json.loads((OUT/'warm_identity.json').read_text())
        if identity['status']!='PASS' or identity['max_log_probability_difference']>=1e-12:raise RuntimeError('CPU warm identity required.')
        check=json.loads((OUT/'cpu.json').read_text())
        changed={k for k in set(check['source'])|set(source) if check['source'].get(k)!=source.get(k)}
        approved=json.loads((OUT/'owner_minimal_preflight.json').read_text()) if (OUT/'owner_minimal_preflight.json').exists() else {}
        permitted=changed=={'train_phase4_posterior_kl_second.py'} and approved.get('previous_trainer_sha256')==check['source'].get('train_phase4_posterior_kl_second.py') and approved.get('trainer_sha256')==source.get('train_phase4_posterior_kl_second.py')
        if check['status']!='PASS' or (changed and not permitted) or check['configuration']!=config:raise RuntimeError('Current representative CPU checks required.')
        if not (rt.OUT/'runout_history_v2/owner_stop_record.json').exists():raise RuntimeError('Do not touch GPU until previous owner stop is recorded.')
        torch.cuda.reset_peak_memory_stats()
    if args.stage=='train':
        check=json.loads((OUT/'probe.json').read_text())
        if check['status']!='PASS' or check['source']!=source or check['configuration']!=config:raise RuntimeError('Current GPU timing/precision probe required.')
        if check['projected_hours_to400']>24:raise RuntimeError('Projected time exceeds24hours: report and wait for owner instruction.')
        if any(len(available_full(j))<64 for j in (2,3)):raise RuntimeError('Require >=64 full-history worlds per basket size before training.')
        if not (OUT/'probes/step_000200.json').exists():raise RuntimeError('Compute fixed baseline before training.')
    state=torch.load(OUT/'latest.pt' if args.resume else WARM,weights_only=True,map_location=device)
    actor=RunoutProductPolicy(state['width']).to(device);incompatible=actor.load_state_dict(state['state_dict'],strict=False)
    if incompatible.unexpected_keys or any(not key.startswith('second.') for key in incompatible.missing_keys):raise RuntimeError('Invalid second-runout warm start.')
    opt=torch.optim.Adam(actor.parameters(),lr=1e-4)
    if args.resume:opt.load_state_dict(state['optimizer'])
    elif opt.state:raise RuntimeError('Warm-start optimizer must be fresh.')
    rng=np.random.default_rng();rng.bit_generator.state=state['rng_state'];step=state['step'];best=state.get('best');exposures=state.get('exposures',{'2':{},'3':{}})
    if args.resume:
        if state['source']!=source or state['configuration']!=config:raise RuntimeError('Resume source/configuration mismatch.')
        torch.set_rng_state(state['torch_rng_state'].cpu())
        if device=='cuda':torch.cuda.set_rng_state_all([v.cpu() for v in state['cuda_rng_states']])
    manifest=dict(status='RUNNING',source=source,configuration=config,initial_step=step,warm_start_sha256=hashlib.sha256(WARM.read_bytes()).hexdigest(),
        final_worlds_used=False,sequential_training=False,decoder_frozen=False,optimizer_reset_at_warm_start=True,optimizer_note='optimizer reset at warm start',optimizer_state_entries_at_start=len(opt.state))
    manifest['owner_minimal_preflight']=json.loads((OUT/'owner_minimal_preflight.json').read_text())
    if args.stage=='train':manifest['baseline_reuse']=json.loads((OUT/'baseline_reuse.json').read_text())
    rt.dump(OUT/(args.stage+'_manifest.json'),manifest)
    try:
        if args.stage in ('cpu','probe'):
            analytic=analytic_check();data=base.pool(2,32,'cpu');times=[];checks=[]
            # Verify logged policy is the same objective/RNG/gradient, not a
            # new policy-training intervention hidden in this objective run.
            if args.stage=='cpu':
                other=deepcopy(actor);old=old_policy_loss(other,data,np.random.default_rng(731),'cpu',states=2,chunk=args.chunk)
                new=policy_loss_logged(actor,data,np.random.default_rng(731),'cpu',states=2,chunk=args.chunk)
                error=max(float((p.grad-q.grad).abs().max()) for p,q in zip(actor.parameters(),other.parameters()))
                if error>1e-10 or old['policy_kl']!=new['policy_kl']:raise RuntimeError('Telemetry changed policy gradients.')
                analytic['policy_gradient_max_error']=error;del other
            for j in ((2,3) if args.stage=='probe' else (2,3,2,3)):
                full=True
                tick=time.perf_counter();opt.zero_grad()
                pol=policy_loss_logged(actor,data,np.random.default_rng(732),device,states=8 if device=='cpu' else 32,chunk=args.chunk)
                groups=draw_history(np.random.default_rng(733+j),j,True,args.history_paths)
                for g in groups:
                    _,detail=history_posterior_loss(actor,g,device,True,args.chunk,weight=(1. if j==2 else 2.)/len(groups),metrics=False);checks.append(dict(products=j,**detail))
                if not all(bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite posterior-supervised gradients.')
                torch.nn.utils.clip_grad_norm_(actor.parameters(),10);opt.step()
                if device=='cuda':torch.cuda.synchronize()
                times.append(dict(products=j,full156=full,seconds=time.perf_counter()-tick))
            # Selected checkpoint CPU/GPU score and gradient agreement remains
            # necessary; this directly compares the newly changed objective.
            precision={}
            if device=='cuda':
                a=RunoutProductPolicy(actor.width);a.load_state_dict({k:v.cpu() for k,v in actor.state_dict().items()})
                g=draw_history(np.random.default_rng(734),3,True,1)[0]
                a.zero_grad();actor.zero_grad()
                lc,_=history_posterior_loss(a,g,'cpu',True,args.chunk,metrics=True)
                lg,_=history_posterior_loss(actor,g,'cuda',True,args.chunk,metrics=True)
                gc=torch.cat([p.grad.double().flatten() for p in a.parameters() if p.grad is not None]);gg=torch.cat([p.grad.cpu().double().flatten() for p in actor.parameters() if p.grad is not None])
                precision=dict(loss_absolute_error=abs(float(lc.detach())-float(lg.detach())),gradient_relative_error=float((gc-gg).norm()/gc.norm()))
                if precision['loss_absolute_error']>1e-5 or precision['gradient_relative_error']>1e-4:raise RuntimeError('New objective CPU/GPU precision check failed.')

            result=dict(status='PASS',source=source,configuration=config,analytic=analytic,update_timings=times,precision=precision,
                histories=checks,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),scope='Preflight only, no trained recovery claim')
            if device=='cuda':result.update(peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2,peak_gpu_reserved_mb=torch.cuda.max_memory_reserved()/1024**2)
            result.update(update_median_seconds=float(np.median([r['seconds'] for r in times])),update_max_seconds=max(r['seconds'] for r in times),projected_hours_to400=float(np.mean([r['seconds'] for r in times])*200/3600))
            # Restore the OLD checkpoint into the extended architecture:
            # old weights restored exactly, new residual zeroed. Exercise
            # this reporting reset on CPU as well as GPU before launch.
            restore=torch.load(WARM,weights_only=True,map_location=device)['state_dict']
            actor.load_state_dict(restore,strict=False)
            with torch.no_grad():
                actor.second[-1].weight.zero_();actor.second[-1].bias.zero_()
            if any(not torch.equal(actor.state_dict()[key],value) for key,value in restore.items()):raise RuntimeError('Baseline warm restoration changed checkpoint200.')
            result['baseline_restore_checked']=True
            if device=='cuda':
                reference=rt.OUT/'posterior_kl_history/probes/step_000200.json'
                baseline=json.loads(reference.read_text())
                audit=dict(reused=True,source=str(reference),source_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),warm_identity=json.loads((OUT/'warm_identity.json').read_text()),four_world_comparison_completed=False,reason='Owner explicitly authorized baseline reuse after CPU warm identity; interrupted four-world check was not completed.')
                rt.dump(OUT/'baseline_reuse.json',audit)
                baseline['baseline_reuse']=audit;baseline['full_probe_estimate_seconds']=baseline['seconds']
                rt.dump(OUT/'probes/step_000200.json',baseline)
                result['baseline_probe_seconds']=baseline['full_probe_estimate_seconds']
                result['baseline_reuse']=json.loads((OUT/'baseline_reuse.json').read_text())
                manifest['baseline_reuse']=result['baseline_reuse']
                result['projected_hours_to400']+=12*result['baseline_probe_seconds']/3600
            rt.dump(OUT/(args.stage+'.json'),result);manifest.update(status='COMPLETE');print(json.dumps(result),flush=True);return
        if not args.resume and (OUT/'latest.pt').exists():raise RuntimeError('Use --resume; preserve existing posterior run.')
        initial=save(actor,opt,rng,step,config,best,exposures)
        if not args.resume:save_torch(OUT/'best.pt',initial)
        data=None;block=None;last_probe=time.perf_counter();training_started=time.perf_counter();last_probe_step=step;six_hour_checked=False
        for current in range(step+1,args.steps+1):
            tick=time.perf_counter();newblock=(current-1)//100
            if newblock!=block:data=base.pool(newblock,32,device);block=newblock
            opt.zero_grad();metrics=policy_loss_logged(actor,data,np.random.default_rng(int(rng.integers(2**31))),device,chunk=args.chunk)
            policy_grad=gradients(actor)
            slot=(current-1)%8;j=2 if slot<4 else 3
            # All history updates use156weeks; windows remain diagnostic only.
            full=True;groups=draw_history(rng,j,full,args.history_paths);details=[]
            for g in groups:
                _,d=history_posterior_loss(actor,g,device,True,args.chunk,weight=(1. if j==2 else 2.)/len(groups));details.append(d)
                key=str(g['seed']);exposures[str(j)][key]=exposures[str(j)].get(key,0)+1
            norms=gradient_metrics(actor,policy_grad);before_response=gradients(actor)
            response=monotone_loss(actor,data,rng,device,args.chunk) if current%25==0 else None
            response_norms=gradient_metrics(actor,before_response) if response else None
            if not all(bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite training gradient.')
            before_clip=float(torch.nn.utils.clip_grad_norm_(actor.parameters(),10));opt.step();torch.cuda.synchronize()
            progress=dict(status='RUNNING',step=current,policy=metrics,history_products=j,full156=full,history_seeds=[g['seed'] for g in groups],
                history=details,history_weight=1. if j==2 else 2.,history_gradient_norms=norms,response=response,
                response_gradient_norms=response_norms,gradient_norm_before_clip=before_clip,
                update_seconds=time.perf_counter()-tick,seconds=time.perf_counter()-start,full_pool_sizes={str(j):len(available_full(j)) for j in (2,3)})
            rt.dump(OUT/'progress.json',progress)
            with (OUT/'training_losses.jsonl').open('a') as f:f.write(json.dumps(progress,allow_nan=False)+'\n')
            if current%25==0 or time.perf_counter()-last_probe>=3600 or current>=300 and last_probe_step<300 or time.perf_counter()-training_started>=21600 and not six_hour_checked:
                save(actor,opt,rng,current,config,best,exposures);probe=evaluate(actor,device,current,args.chunk)
                probe.update(full_pool_sizes={str(j):len(available_full(j)) for j in (2,3)},exposures=exposures)
                rt.dump(OUT/'probes'/f'step_{current:06d}.json',probe)
                last_probe=time.perf_counter();last_probe_step=current
                if current==300 or time.perf_counter()-training_started>=21600:
                    original=json.loads((OUT/'probes/step_000200.json').read_text())
                    comparison=[]
                    for size in (2,3):
                        before=next(r for r in original['summary'] if r['products']==size and r['cohort']=='original156')
                        after=next(r for r in probe['summary'] if r['products']==size and r['cohort']=='original156')
                        comparison.append(dict(products=size,baseline=before['mean_K_rms_displacement'],current=after['mean_K_rms_displacement'],improved=after['mean_K_rms_displacement']<before['mean_K_rms_displacement']))
                    heldout=[]
                    for size in (2,3):
                        b=next(r for r in original['summary'] if r['products']==size and r['cohort']=='heldout156')
                        a=next(r for r in probe['summary'] if r['products']==size and r['cohort']=='heldout156')
                        heldout.append(a['mean_K_rms_displacement']<b['mean_K_rms_displacement'])
                    stop=not(all(r['improved'] for r in comparison) or all(heldout))
                    rt.dump(OUT/'stop_rule_100_updates.json',dict(comparison=comparison,heldout_improved=heldout,stop=stop))
                    if time.perf_counter()-training_started>=21600:six_hour_checked=True
                    if stop:manifest.update(status='STOPPED_NO_FULL_HISTORY_IMPROVEMENT',step=current);break
            if current%200==0:
                selection_args=argparse.Namespace(selection_worlds=32,selection_histories=8,device=device,chunk=args.chunk)
                score=base.selection(actor,selection_args,current);rank=(not score['primary_gate_passed'],score['fidelity_score'])
                improved=best is None or rank<tuple(best)
                if improved:best=rank
                selected=save(actor,opt,rng,current,config,best,exposures)
                if improved:save_torch(OUT/'best.pt',selected)
            manifest.update(step=current);rt.dump(OUT/'train_manifest.json',manifest)
        else:manifest.update(status='COMPLETE',step=args.steps)
    except BaseException as error:manifest.update(status='FAILED',error=str(error));raise
    finally:manifest['seconds']=time.perf_counter()-start;rt.dump(OUT/(args.stage+'_manifest.json'),manifest)


if __name__=='__main__':main()

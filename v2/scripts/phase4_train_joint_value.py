"""Simulation-only joint-value training with CPU and measured GPU preflights.

Control targets come from max-entropy Bellman policy updates in the known
synthetic simulator. The independent NumPy optimal solver is reserved for V1.
Prediction evaluates neural successor values once; it performs no DP update.
"""
import argparse,hashlib,json,time,traceback
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from datetime import datetime,timezone
import phase4_runtime as runtime
import numpy as np
import torch
from phase4_worlds import scenarios,world
from phase4_basket import take_world
from phase4_joint import prepare,evaluate,improve
from phase4_joint_value import JointValue,table_value,soft_policy_from_table,baseline_at,upgrade_value_state
from phase4_value_actor import ValueTripPolicy,policy_table,delta_table,cache_future
from phase4_value_worlds import ensure_consistent_worlds

OUT=runtime.OUT/'joint_value';DATA=runtime.DATA/'joint_value'
GATE=dict(mean_tv=.03,percentile95_tv=.10)


def hash_file(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def require_cpu():
    critic=json.loads((OUT/'cpu_control.json').read_text());actor=json.loads((OUT/'cpu_actor.json').read_text())
    if not all(r['final']['mean_tv']<=.03 for r in critic['records']) or actor['status']!='PASS':raise RuntimeError('CPU critic/actor fits have not passed; do not scale.')
    if json.loads((OUT/'baseline_contract_cpu.json').read_text())['status']!='PASS':raise RuntimeError('The independent value contract has not passed CPU checks.')
    saved=torch.load(OUT/'cpu_control_fixture_2.pt',weights_only=True,map_location='cpu')
    candidate=JointValue(saved['width']);candidate.load_state_dict(upgrade_value_state(candidate,saved['state_dict']))


def optimizer_for(critic,lr=.001):
    phase=list(critic.phase_item.parameters())+list(critic.phase_pool.parameters());ids={id(p) for p in phase}
    fast=[p for p in critic.parameters() if id(p) not in ids]
    return torch.optim.Adam([dict(params=fast,lr=lr,base_lr=lr),dict(params=phase,lr=lr/20,base_lr=lr/20)])


def check_gradient(network):
    if not all(torch.isfinite(p.grad).all() for p in network.parameters() if p.grad is not None):raise RuntimeError('Nonfinite neural gradient; training stopped.')
    torch.nn.utils.clip_grad_norm_(network.parameters(),10)


@torch.no_grad()
def control_target(m):
    value=torch.zeros((3,m['s']),device=m['cost'].device,dtype=torch.float64)
    policy,logs,_=soft_policy_from_table(m,value)
    for iteration in range(1,101):
        value=evaluate(m,policy,logs);updated,newlogs=improve(m,value)
        change=float((updated-policy).abs().sum(-1).max()/2);policy,logs=updated,newlogs
        if change<=1e-7:break
    else:raise RuntimeError('Synthetic max-entropy control training did not converge.')
    value=evaluate(m,policy,logs);return value-value[:,0:1],iteration


def preflight():
    require_cpu();start=time.perf_counter();s=scenarios(4,3,97314,small=True)[3]
    # Pack/tier/flat CPU path uses the same value and actor updates as scaling.
    cpu_world=ensure_consistent_worlds([world([s],baseline='surrogate')])[0][0]
    m=prepare(cpu_world);critic=JointValue(64);actor=ValueTripPolicy(64)
    target,_=control_target(m);optimizer=optimizer_for(critic)
    for _ in range(3):
        optimizer.zero_grad();loss=((table_value(critic,m)-target)/s.sigma).square().mean();loss.backward();check_gradient(critic);optimizer.step()
    with torch.no_grad():teacher,_,_=soft_policy_from_table(m,table_value(critic,m));future=cache_future(critic,m);delta=delta_table(critic,m)
    opt=torch.optim.Adam(actor.parameters(),lr=.001)
    for _ in range(3):
        opt.zero_grad();p,logs=policy_table(actor,critic,m,delta,future_cache=future)
        clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs));loss=-(teacher*clean).sum(-1).mean();loss.backward();check_gradient(actor);opt.step()
    cpu_seconds=time.perf_counter()-start
    if not torch.cuda.is_available():raise RuntimeError('Authorized GPU is unavailable; CPU preflight is saved but scaling is not started.')
    torch.cuda.reset_peak_memory_stats();w={k:v.cuda() for k,v in m['world'].items()};gm=prepare(w);gc=JointValue(96).cuda();go=optimizer_for(gc)
    gt,_=control_target(gm);start=time.perf_counter()
    for _ in range(5):
        go.zero_grad();loss=((table_value(gc,gm)-gt)/s.sigma).square().mean();loss.backward();check_gradient(gc);go.step()
    torch.cuda.synchronize();gpu_seconds=time.perf_counter()-start
    result=dict(status='PASS',cpu_seconds=cpu_seconds,gpu_five_steps_seconds=gpu_seconds,
        peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_mb=torch.cuda.max_memory_reserved()/1024**2,
        device=torch.cuda.get_device_name(),products=3,schedules=[i.schedule for i in s.items])
    runtime.dump(OUT/'joint_gpu_probe.json',result)
    if result['peak_reserved_mb']>torch.cuda.get_device_properties(0).total_memory/1024**2*.75:raise RuntimeError('GPU preflight exceeds the memory budget.')
    del gm,gc,go,gt,w,m,critic,actor;torch.cuda.empty_cache()
    return result


def build_dataset(name,count,products,seed,device='cuda'):
    folder=DATA/name;folder.mkdir(parents=True,exist_ok=True)
    legacy=hashlib.sha256(('schema1:'+str(count)+':'+str(products)+':'+str(seed)+':'+
        ''.join(hash_file(runtime.ROOT/'scripts'/p) for p in ('phase4_exact.py','phase4_joint.py','phase4_worlds.py','phase4_scenarios.py','phase4_single.py'))+
        hash_file(runtime.OUT/'single_decoder.pt')).encode()).hexdigest()
    fingerprint=hashlib.sha256((legacy+hash_file(runtime.ROOT/'scripts/phase4_value_worlds.py')).encode()).hexdigest()
    cache=folder/'dataset.pt';meta=folder/'manifest.json'
    if cache.exists() and meta.exists() and json.loads(meta.read_text())['fingerprint']==fingerprint:
        stored=torch.load(cache,weights_only=True,map_location='cpu')
        return stored
    prior=json.loads(meta.read_text()) if meta.exists() else {}
    if cache.exists() and meta.exists() and (prior.get('fingerprint')==legacy or prior.get('previous_fingerprint')==legacy or prior.get('control_primitives_fingerprint')==legacy):
        # Exact joint control targets depend on primitives, not on the neural
        # baseline. Retain those targets and explicitly migrate only features.
        import shutil
        tag='baseline_v1' if prior.get('fingerprint')==legacy else 'before_order_forecasts'
        backup=folder/('dataset_'+tag+'.pt')
        if not backup.exists():shutil.copyfile(cache,backup);shutil.copyfile(meta,folder/('manifest_'+tag+'.json'))
        stored=torch.load(cache,weights_only=True,map_location='cpu')
        stored['worlds'],baseline=ensure_consistent_worlds(stored['worlds'],device)
        pending=cache.with_suffix('.pending');torch.save(stored,pending);pending.replace(cache)
        previous=json.loads(meta.read_text());previous.update(fingerprint=fingerprint,previous_fingerprint=prior['fingerprint'],control_primitives_fingerprint=legacy,
            baseline_contract=baseline,control_targets_unchanged=True)
        runtime.dump(meta,previous);print(f'Migrated independent-value features: {name}',flush=True);return stored
    settings=scenarios(count,products,seed,small=True);worlds=[];targets=[];counts=[];start=time.perf_counter()
    for index,s in enumerate(settings):
        w=world([s],device,baseline='surrogate');w=ensure_consistent_worlds([w],device)[0][0];m=prepare(w);target,iterations=control_target(m)
        worlds.append({k:v.cpu() for k,v in w.items()});targets.append(target.cpu());counts.append(iterations)
        del m,w,target
        if (index+1)%32==0:print(f'Joint RL {name}: {index+1}/{count}, {time.perf_counter()-start:.1f}s',flush=True)
    stored=dict(worlds=worlds,targets=targets)
    pending=cache.with_suffix('.pending');torch.save(stored,pending);pending.replace(cache)
    runtime.dump(meta,dict(fingerprint=fingerprint,control_primitives_fingerprint=legacy,worlds=count,products=products,seed=seed,
        seconds=time.perf_counter()-start,max_control_iterations=max(counts),real_purchase_rows_used=0,
        training_targets='Own known-model maximum-entropy Bellman policy updates; independent reference labels unused.'))
    runtime.dump(folder/'scenarios.json',[asdict(s) for s in settings]);return stored


def flat_dataset(stored,device='cuda'):
    # Critic features need no action padding. Only independent value grids are
    # padded, and genuine states never interpolate beyond an item's capacity.
    worlds=stored['worlds'];j=worlds[0]['money'].shape[1];grid=max(w['base_values'].shape[-1] for w in worlds)
    keys=('context','money','sigma','shared','beta','transition');packed={k:torch.cat([w[k] for w in worlds]).to(device) for k in keys}
    packed['base_values']=torch.cat([torch.nn.functional.pad(w['base_values'],(0,grid-w['base_values'].shape[-1])) for w in worlds]).to(device)
    packed['base_trips']=torch.cat([torch.nn.functional.pad(w['base_trips'],(0,grid-w['base_trips'].shape[-1])) for w in worlds]).to(device)
    actions=max(w['quantities'].shape[-1] for w in worlds)
    packed['quantities']=torch.cat([torch.nn.functional.pad(w['quantities'],(0,actions-w['quantities'].shape[-1])) for w in worlds]).to(device)
    packed['action_valid']=torch.cat([torch.nn.functional.pad(w['action_valid'],(0,actions-w['action_valid'].shape[-1])) for w in worlds]).to(device)
    packed['pack_counts']=torch.cat([torch.nn.functional.pad(w['pack_counts'],(0,0,0,actions-w['pack_counts'].shape[-2])) for w in worlds]).to(device)
    stocks=[];prices=[];values=[];offsets=[];lengths=[];offset=0
    for w,target in zip(worlds,stored['targets']):
        grids=[torch.arange(int(c*2)+1).float()*.5 for c in w['context'][0,:,5]]
        inventory=torch.cartesian_prod(*grids).reshape(-1,j);s=len(inventory)
        stocks.append(inventory.repeat(3,1));prices.append(torch.arange(3).repeat_interleave(s));values.append(target.reshape(-1))
        offsets.append(offset);lengths.append(s*3);offset+=s*3
    return dict(world=packed,stocks=torch.cat(stocks).to(device),prices=torch.cat(prices).to(device),values=torch.cat(values).to(device),
        offsets=torch.tensor(offsets,device=device),lengths=torch.tensor(lengths,device=device))


def sample_batch(data,worlds=16,states=64):
    n=len(data['offsets']);owners=torch.randint(n,(worlds,),device=data['stocks'].device).repeat_interleave(states)
    local=(torch.rand(len(owners),device=owners.device)*data['lengths'][owners]).long();ids=data['offsets'][owners]+local
    return take_world(data['world'],owners),data['stocks'][ids],data['prices'][ids],data['values'][ids]


class PhysicsCache:
    def __init__(self,collections,device='cuda'):
        self.collections=collections;self.entries=OrderedDict();self.bytes=0
        self.device=device;self.budget=int(torch.cuda.get_device_properties(0).total_memory*.4) if device=='cuda' else 512*1024**2

    def get(self,j,index):
        key=(j,index)
        if key in self.entries:
            m,size=self.entries.pop(key);self.entries[key]=(m,size);return m
        stored=self.collections[j];w={k:v.to(self.device) for k,v in stored['worlds'][index].items()};m=prepare(w)
        # Simulated training stocks, usage and quantities lie on the .5 grid:
        # only the lower interpolation corner has nonzero weight.
        if not all(bool(torch.all(weight==0)) for weight in m['weights'][1:]):raise RuntimeError('Training cache cannot discard nonzero interpolation weights.')
        m.pop('corners');m.pop('weights')
        n=len(m['stocks']);m['expanded']={k:v.expand(n,*v.shape[1:]) for k,v in w.items()}
        with torch.no_grad():m['teacher']=soft_policy_from_table(m,stored['targets'][index].to(self.device))[0]
        storages=set()
        def size_of(value):
            if isinstance(value,torch.Tensor):
                storage=value.untyped_storage();key=(str(value.device),storage.data_ptr())
                if key in storages:return 0
                storages.add(key);return storage.nbytes()
            if isinstance(value,dict):return sum(size_of(v) for v in value.values())
            return 0
        size=size_of(m)
        while self.entries and self.bytes+size>self.budget:
            _,(_,old)=self.entries.popitem(last=False);self.bytes-=old
        if size<=self.budget:self.entries[key]=(m,size);self.bytes+=size
        return m


@torch.no_grad()
def validate_critic(critic,collections,limit=8):
    groups={};records=[]
    for j,stored in collections.items():
        scores=[]
        for index in range(min(limit,len(stored['worlds']))):
            w={k:v.cuda() for k,v in stored['worlds'][index].items()};m=prepare(w)
            actual,_,_=soft_policy_from_table(m,table_value(critic,m));target,_,_=soft_policy_from_table(m,stored['targets'][index].cuda())
            score=float((actual-target).abs().sum(-1).mean()/2);scores.append(score);records.append(dict(products=j,setting=index,mean_tv=score))
        groups[str(j)]=dict(settings=len(scores),mean_tv=float(np.mean(scores)),percentile95_tv=float(np.quantile(scores,.95)))
    passed=all(row['mean_tv']<=GATE['mean_tv'] and row['percentile95_tv']<=GATE['percentile95_tv'] for row in groups.values())
    return dict(passed=passed,by_products=groups,records=records)


def train_critic(count=512,steps=8000,policy_steps=8000,resume=False):
    preflight();torch.manual_seed(97314)
    train={j:build_dataset('critic_train_'+str(j),count,j,107314+j) for j in (2,3)}
    validation={j:build_dataset('critic_validation_'+str(j),32,j,207314+j) for j in (2,3)}
    batches={j:flat_dataset(stored) for j,stored in train.items()}
    critic=JointValue(96).cuda();optimizer=optimizer_for(critic);start_step=0;checkpoint=OUT/'critic_training.pt'
    if resume and checkpoint.exists():
        saved=torch.load(checkpoint,weights_only=True,map_location='cuda')
        if saved.get('version')!=critic.version:
            saved=torch.load(OUT/'critic_best.pt',weights_only=True,map_location='cuda')
            critic.load_state_dict(upgrade_value_state(critic,saved['state_dict']))
            print('Explicit zero-column upgrade of joint-value features; optimizer restarted.',flush=True)
        else:critic.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer']);start_step=saved['step']
    best=float('inf');history=[];elapsed_before=0
    if resume and (OUT/'critic_best.pt').exists():
        previous=torch.load(OUT/'critic_best.pt',weights_only=True,map_location='cpu')
        best=sum(r['mean_tv']+r['percentile95_tv'] for r in previous['validation']['by_products'].values())
        if start_step and (OUT/'critic_training_history.json').exists():
            history=json.loads((OUT/'critic_training_history.json').read_text());elapsed_before=history[-1]['seconds']
    physics=PhysicsCache(train);start=time.perf_counter();total=steps+policy_steps
    for iteration in range(start_step,total):
        optimizer.zero_grad();phase='value' if iteration<steps else 'policy'
        if phase=='value':
            w,stock,price,target=sample_batch(batches[2 if iteration%2==0 else 3])
            value=critic(w,stock,price);loss=((value-target)/w['sigma'].double()).square().mean()
        else:
            # Calibrate joint continuation differences through full economic
            # action probabilities; no learned immediate-cost correction.
            objectives=[]
            for slot in range(2):
                j=2 if (iteration+slot)%2==0 else 3;index=int(torch.randint(count,(1,)))
                m=physics.get(j,index)
                _,logs,_=soft_policy_from_table(m,table_value(critic,m))
                target=m['teacher']
                clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs));objectives.append(-(target*clean).sum(-1).mean())
            loss=torch.stack(objectives).mean()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite joint-value training loss')
        loss.backward();check_gradient(critic);optimizer.step()
        for group in optimizer.param_groups:group['lr']=group['base_lr']*(.1+.9*(1-iteration/total))
        if (iteration+1)%500==0 or iteration==start_step:
            score=validate_critic(critic,validation,8);fit=validate_critic(critic,train,8)
            objective=sum(r['mean_tv']+r['percentile95_tv'] for r in score['by_products'].values())
            row=dict(step=iteration+1,phase=phase,loss=float(loss.detach()),validation=score,training_fit=fit,
                physics_cache_mb=physics.bytes/1024**2,seconds=elapsed_before+time.perf_counter()-start);history.append(row)
            print(json.dumps(row),flush=True);runtime.dump(OUT/'critic_training_history.json',history)
            saved=dict(state_dict=critic.state_dict(),width=96,version=critic.version,step=iteration+1,optimizer=optimizer.state_dict(),
                training_worlds_per_size=count,validation=score,real_purchase_rows_used=0)
            torch.save(saved,checkpoint)
            if objective<best:best=objective;torch.save(saved,OUT/'critic_best.pt')
    saved=torch.load(OUT/'critic_best.pt',weights_only=True,map_location='cuda');critic.load_state_dict(upgrade_value_state(critic,saved['state_dict']))
    score=validate_critic(critic,validation,32)
    runtime.dump(OUT/'critic_validation.json',dict(status='PASS' if score['passed'] else 'FAILED',gate=GATE,**score,
        real_purchase_rows_used=0,peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2))
    if not score['passed']:raise RuntimeError('Joint critic failed validation; actor is not promoted.')
    return critic


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('probe','critic'),default='probe')
    parser.add_argument('--settings',type=int,default=512);parser.add_argument('--value-steps',type=int,default=8000);parser.add_argument('--policy-steps',type=int,default=8000);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    manifest=dict(status='RUNNING',stage=args.stage,started_utc=datetime.now(timezone.utc).isoformat(),real_purchase_rows_used=0,
        production_decoder_unchanged=True,code_sha256={p.name:hash_file(p) for p in (runtime.ROOT/'scripts').glob('*phase4*.py')})
    runtime.dump(OUT/'gpu_run_manifest.json',manifest)
    try:
        if args.stage=='probe':preflight()
        else:train_critic(args.settings,args.value_steps,args.policy_steps,args.resume)
        manifest.update(status='GPU_PROBE_PASS' if args.stage=='probe' else 'CRITIC_VALIDATION_PASS')
    except BaseException as error:
        manifest.update(status='FAILED',error=str(error),traceback=traceback.format_exc());raise
    finally:
        manifest['finished_utc']=datetime.now(timezone.utc).isoformat();runtime.dump(OUT/'gpu_run_manifest.json',manifest)


if __name__=='__main__':main()

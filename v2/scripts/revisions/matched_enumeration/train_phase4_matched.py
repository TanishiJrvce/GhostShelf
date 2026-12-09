"""Fresh matched-world stream for policy and parameter-likelihood agreement.

Each update contains 16 pairs = 32 distinct worlds, half of each basket size.
Synthetic targets come from the known-model maximum-entropy planner. Each
shard is generated under a new seed and used for a declared number of updates;
selection settings have separate seeds, and no final V1 worlds are read.
"""
import argparse,hashlib,json,time,inspect
from dataclasses import replace
import phase4_runtime as rt
import numpy as np
import torch
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_joint import prepare
from phase4_joint_value import soft_policy_from_table
from phase4_train_joint_value import control_target
from phase4_sigma_replay import collate,predict
from phase4_sequential_actor import SequentialTripPolicy
from phase4_likelihood_agreement import matched_agreement,controls
from phase4_io import save_torch
from train_phase4_sequential import assess
from phase4_sigma_batch import WorkspaceCache
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'matched_sequential';DATA=rt.DATA/'matched_sequential'


def code_hashes():
    return {n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in
        ('train_phase4_matched.py','phase4_sequential_actor.py','phase4_likelihood_agreement.py','phase4_sigma_replay.py')}


@torch.no_grad()
def generate(pairs,seed,device):
    primitives={n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in
        ('phase4_worlds.py','phase4_value_worlds.py','phase4_joint.py','phase4_joint_value.py','phase4_exact.py','phase4_single.py','phase4_train_joint_value.py')}
    fingerprint=dict(seed=seed,pairs_per_size=pairs,source=primitives,generator=hashlib.sha256(inspect.getsource(generate).encode()).hexdigest())
    digest=hashlib.sha256(json.dumps(fingerprint,sort_keys=True).encode()).hexdigest()[:12]
    folder=DATA/(str(seed)+'_'+digest);meta=folder/'manifest.json'; cache=folder/'pairs.pt'
    if meta.exists() and json.loads(meta.read_text()).get('fingerprint')==fingerprint:
        return torch.load(cache,weights_only=True,map_location='cpu')
    result={2:[],3:[]};rng=np.random.default_rng(seed)
    for j in (2,3):
        for index,base in enumerate(scenarios(pairs,j,seed+j,small=True)):
            # Equal-cost candidates are deliberately avoided; zero K remains in support.
            k0=float(rng.uniform(0,4));k1=float(rng.uniform(0,4))
            if index%4==0:k0=0.
            first=replace(base,shared_order_cost=k0)
            second=replace(base,shared_order_cost=k1)
            if index%2:
                grid=np.arange(.5,base.items[0].capacity/2+.01,.5)
                options=grid[grid!=base.items[0].usage]
                if len(options):second=replace(second,items=(replace(base.items[0],usage=float(rng.choice(options))),)+base.items[1:])
            pair=[]
            for setting in (first,second):
                w=value_world([setting],device,baseline='exact');m=prepare(w);target,_=control_target(m)
                p,_,_=soft_policy_from_table(m,target)
                pair.append(dict(world={k:v.cpu() for k,v in w.items()},stocks=m['stocks'].cpu(),prices=m['prices'].cpu(),
                    actions=m['actions'].cpu(),teacher=p.reshape(-1,m['a']).float().cpu(),
                    future=torch.zeros((len(m['stocks']),4,j,w['quantities'].shape[-1])),products=j,action_columns=w['quantities'].shape[-1]))
            if not torch.equal(pair[0]['stocks'],pair[1]['stocks']) or not torch.equal(pair[0]['actions'],pair[1]['actions']):
                raise RuntimeError('Matched states/actions do not align physically.')
            result[j].append(pair)
    save_torch(cache,result);rt.dump(meta,dict(status='COMPLETE',fingerprint=fingerprint,worlds=4*pairs))
    return result


def update(actor,pairs,opt,rng,device):
    opt.zero_grad(); losses=[]; diagnostics=[]
    for j in (2,3):
        # Eight distinct pairs per size, hence 32 unique worlds per optimizer step.
        indices=rng.choice(len(pairs[j]),8,replace=False)
        selected=[];selections=[]
        for index in indices:
            pair=pairs[j][int(index)];ids=torch.as_tensor(rng.integers(len(pair[0]['stocks']),size=16))
            selected.extend(pair);selections.extend([ids,ids])
        batch=collate(selected,selections,device);_,logs=predict(actor,batch)
        loss,parts=matched_agreement(batch['target'].reshape(8,2,16,-1),logs.reshape(8,2,16,-1))
        (loss/2).backward();losses.append(float(loss.detach()));diagnostics.append(float(parts['parameter_posterior_kl']))
    if not all(bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite matched-world gradient.')
    torch.nn.utils.clip_grad_norm_(actor.parameters(),10);opt.step()
    return dict(loss=float(np.mean(losses)),parameter_posterior_kl=float(np.mean(diagnostics)))


def validation(actor,records,device):
    from phase4_train_sigma_actor import assess as replay_assess
    result=replay_assess(actor,{j:[r for pair in records[j] for r in pair] for j in (2,3)},device,limit=32)
    rng=np.random.default_rng(964091);losses=[];ratios=[]
    with torch.no_grad():
        for j in (2,3):
            for start in range(0,len(records[j]),2):
                selected=[];selections=[];group=records[j][start:start+2]
                for pair in group:
                    ids=torch.as_tensor(rng.integers(len(pair[0]['stocks']),size=64))
                    selected.extend(pair);selections.extend([ids,ids])
                b=collate(selected,selections,device);_,logs=predict(actor,b)
                loss,parts=matched_agreement(b['target'].reshape(len(group),2,64,-1),logs.reshape(len(group),2,64,-1))
                losses.append(float(loss));ratios.append(float(parts['parameter_posterior_kl']))
    result.update(matched_selection_loss=float(np.mean(losses)),parameter_posterior_kl=float(np.mean(ratios)))
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('dry','probe','train'),default='dry');ap.add_argument('--device',default='cpu');ap.add_argument('--shards',type=int,default=8);ap.add_argument('--pairs',type=int,default=128);ap.add_argument('--updates',type=int,default=500);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(264091);OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter();code=code_hashes()
    if args.stage!='dry':
        dry=json.loads((OUT/'cpu_dry.json').read_text())
        if dry['status']!='PASS' or dry['code_sha256']!=code:raise RuntimeError('Pass the current matched CPU path first.')
    if args.stage=='train':
        fit=json.loads((rt.OUT/'sequential_conditional/cpu_dry.json').read_text())
        history=json.loads((rt.OUT/'sequential_conditional/history.json').read_text())
        probe=json.loads((OUT/'gpu_probe.json').read_text())
        if fit['status']!='PASS' or not history or probe['code_sha256']!=code or probe['status']!='PASS':
            raise RuntimeError('Pass exact-contract CPU checks, demonstrate fixed-world learning, and pass the GPU probe before broader training.')
    actor=SequentialTripPolicy().to(args.device);opt=torch.optim.Adam(actor.parameters(),lr=.0005);rng=np.random.default_rng(264091)
    manifest=dict(status='RUNNING',args=vars(args),code_sha256=code,decoder_frozen=False,final_worlds_used=False)
    rt.dump(OUT/(args.stage+'_manifest.json'),manifest)
    try:
        if args.stage=='dry':
            if args.device!='cpu':raise ValueError('CPU first.')
            check=controls();records=generate(8,364091,'cpu');losses=[update(actor,records,opt,rng,'cpu') for _ in range(3)]
            checked_selection=validation(actor,{j:records[j][:2] for j in (2,3)},'cpu')
            rt.dump(OUT/'cpu_dry.json',dict(status='PASS',code_sha256=code,controls=check,losses=losses,
                seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),worlds_per_update=32,selection=checked_selection))
        elif args.stage=='probe':
            if args.device!='cuda':raise ValueError('Use cuda for the measured GPU probe.')
            torch.cuda.reset_peak_memory_stats();records=generate(8,364092,args.device)
            losses=[update(actor,records,opt,rng,args.device) for _ in range(3)]
            torch.cuda.synchronize()
            result=dict(status='PASS',code_sha256=code,losses=losses,seconds=time.perf_counter()-start,
                peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2,worlds_per_update=32)
            if result['peak_gpu_mb']>torch.cuda.get_device_properties(0).total_memory/1024**2*.85:raise RuntimeError('Optimize memory before broader training.')
            rt.dump(OUT/'gpu_probe.json',result);print(json.dumps(result),flush=True)
        else:
            saved=torch.load(rt.OUT/'sequential_conditional/best.pt',weights_only=True,map_location=args.device);actor.load_state_dict(saved['state_dict'])
            selection=generate(16,464091,args.device);best=float('inf');history=[];step=0;first=0
            if args.resume:
                saved=torch.load(OUT/'latest.pt',weights_only=True,map_location=args.device)
                if saved['code_sha256']!=code or saved['updates_per_shard']!=args.updates or saved['pairs_per_size']!=args.pairs:raise RuntimeError('Resume configuration changed; preserve this run before revising.')
                actor.load_state_dict(saved['state_dict']);opt.load_state_dict(saved['optimizer']);rng.bit_generator.state=saved['rng_state']
                first=step=saved['step'];history=json.loads((OUT/'history.json').read_text());best=min(r['validation']['matched_selection_loss'] for r in history)
            for shard in range(first//args.updates,args.shards):
                records=generate(args.pairs,564091+shard*1000,args.device)
                for _ in range(max(0,first-shard*args.updates),args.updates):
                    step+=1;row=update(actor,records,opt,rng,args.device)
                    if step%100==0:
                        score=validation(actor,selection,args.device);criterion=score['matched_selection_loss']
                        row.update(step=step,shard=shard,validation=score,seconds=time.perf_counter()-start);history.append(row)
                        rt.dump(OUT/'history.json',history)
                        state=dict(state_dict=actor.state_dict(),width=actor.width,version=actor.version,step=step,shard=shard,
                            optimizer=opt.state_dict(),rng_state=rng.bit_generator.state,code_sha256=code,
                            updates_per_shard=args.updates,pairs_per_size=args.pairs,training_worlds_generated=(shard+1)*4*args.pairs)
                        save_torch(OUT/'latest.pt',state)
                        if criterion<best:best=criterion;save_torch(OUT/'best.pt',state)
                        print(json.dumps(row),flush=True)
        manifest.update(status='COMPLETE',seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
    except BaseException as e:manifest.update(status='FAILED',error=str(e));raise
    finally:rt.dump(OUT/(args.stage+'_manifest.json'),manifest)


if __name__=='__main__':main()

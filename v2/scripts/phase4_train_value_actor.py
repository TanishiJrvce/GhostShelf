"""Train the scalable four-plan actor against a validated learned joint value."""
import argparse,hashlib,json,time,traceback
from datetime import datetime,timezone
import phase4_runtime as runtime
import numpy as np
import torch
from phase4_joint_value import JointValue,table_value,soft_policy_from_table
from phase4_value_actor import ValueTripPolicy,delta_table,cache_future
from phase4_joint import prepare
from phase4_basket import take_world
from phase4_train_joint_value import OUT,GATE,build_dataset,check_gradient,require_cpu


@torch.no_grad()
def build_records(critic,stored,name):
    records=[];start=time.perf_counter()
    for index,wcpu in enumerate(stored['worlds']):
        w={k:v.cuda() for k,v in wcpu.items()};m=prepare(w)
        value=table_value(critic,m);teacher,_,_=soft_policy_from_table(m,value)
        true,_,_=soft_policy_from_table(m,stored['targets'][index].cuda())
        delta=delta_table(critic,m);future=cache_future(critic,m,delta)
        records.append(dict(world=wcpu,stocks=m['stocks'].cpu(),prices=m['prices'].cpu(),actions=m['actions'].cpu(),
            teacher=teacher.reshape(-1,m['a']).float().cpu(),true=true.reshape(-1,m['a']).float().cpu(),
            future=future.float().cpu(),s=m['s'],a=m['a']))
        if (index+1)%64==0:print(f'Value-conditioned actor replay {name}: {index+1}/{len(stored["worlds"])}; {time.perf_counter()-start:.1f}s',flush=True)
    return records


def prediction(actor,critic,record,ids=None):
    if ids is None:ids=torch.arange(len(record['stocks']))
    w={k:v.cuda() for k,v in record['world'].items()};owner=torch.zeros(len(ids),device='cuda',dtype=torch.long)
    expanded=take_world(w,owner);stock=record['stocks'][ids].cuda();price=record['prices'][ids].cuda();future=record['future'][ids].double().cuda()
    # No reference value, Bellman backup, policy evaluation or DP refinement.
    d=actor.distribution(expanded,stock,price,critic,future=future)
    actions=record['actions'].cuda()[None].expand(len(ids),-1,-1)
    logs=actor.log_prob(d,actions);return logs.exp(),logs


@torch.no_grad()
def validate(actor,critic,collections,limit=8):
    groups={};records=[]
    for j,collection in collections.items():
        scores=[];imitation=[]
        for index,record in enumerate(collection[:limit]):
            pieces=[]
            for ids in torch.arange(len(record['stocks'])).split(128):pieces.append(prediction(actor,critic,record,ids)[0].cpu())
            p=torch.cat(pieces)
            score=float((p-record['true']).abs().sum(-1).mean()/2);imit=float((p-record['teacher']).abs().sum(-1).mean()/2)
            scores.append(score);imitation.append(imit);records.append(dict(products=j,setting=index,mean_tv=score,critic_imitation_tv=imit))
        groups[str(j)]=dict(settings=len(scores),mean_tv=float(np.mean(scores)),percentile95_tv=float(np.quantile(scores,.95)),mean_critic_imitation_tv=float(np.mean(imitation)))
    return dict(passed=all(r['mean_tv']<=GATE['mean_tv'] and r['percentile95_tv']<=GATE['percentile95_tv'] for r in groups.values()),by_products=groups,records=records)


def train(steps=16000,resume=False):
    require_cpu();report=json.loads((OUT/'critic_validation.json').read_text())
    if report['status']!='PASS':raise RuntimeError('The learned joint critic has not passed validation; do not scale actor learning.')
    saved=torch.load(OUT/'critic_best.pt',weights_only=True,map_location='cuda');critic=JointValue(saved['width']).cuda();critic.load_state_dict(saved['state_dict']);critic.eval()
    for p in critic.parameters():p.requires_grad_(False)
    count=saved['training_worlds_per_size'];torch.manual_seed(183214)
    training={j:build_records(critic,build_dataset('critic_train_'+str(j),count,j,107314+j),'train_'+str(j)) for j in (2,3)}
    validation={j:build_records(critic,build_dataset('critic_validation_'+str(j),32,j,207314+j),'validation_'+str(j)) for j in (2,3)}
    actor=ValueTripPolicy(64).cuda();optimizer=torch.optim.Adam(actor.parameters(),lr=.0005);first=0;path=OUT/'actor_training.pt'
    if resume and path.exists():
        previous=torch.load(path,weights_only=True,map_location='cuda')
        if previous['critic_sha256']!=hashlib.sha256((OUT/'critic_best.pt').read_bytes()).hexdigest():raise RuntimeError('Actor resume critic has changed; use a fresh actor run.')
        actor.load_state_dict(previous['state_dict']);optimizer.load_state_dict(previous['optimizer']);first=previous['step']
    history=[];best=float('inf');start=time.perf_counter();rng=np.random.default_rng(183214)
    for iteration in range(first,steps):
        optimizer.zero_grad();objectives=[]
        for slot in range(4):
            j=2 if slot%2==0 else 3;record=training[j][int(rng.integers(count))]
            ids=torch.randint(len(record['stocks']),(64,));p,logs=prediction(actor,critic,record,ids)
            target=record['teacher'][ids].double().cuda();clean=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))
            objectives.append((target*(target.clamp(min=1e-300).log()-clean)).sum(-1).mean())
        loss=torch.stack(objectives).mean()
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite whole-trip actor objective')
        loss.backward();check_gradient(actor);optimizer.step()
        for group in optimizer.param_groups:group['lr']=.0005*(.1+.9*(1-iteration/steps))
        if (iteration+1)%500==0 or iteration==first:
            score=validate(actor,critic,validation,8);fit=validate(actor,critic,training,8)
            objective=sum(r['mean_tv']+r['percentile95_tv'] for r in score['by_products'].values())
            row=dict(step=iteration+1,loss=float(loss.detach()),validation=score,training_fit=fit,seconds=time.perf_counter()-start);history.append(row)
            print(json.dumps(row),flush=True);runtime.dump(OUT/'actor_training_history.json',history)
            checkpoint=dict(state_dict=actor.state_dict(),width=64,version=actor.version,step=iteration+1,optimizer=optimizer.state_dict(),
                critic_sha256=hashlib.sha256((OUT/'critic_best.pt').read_bytes()).hexdigest(),real_purchase_rows_used=0)
            torch.save(checkpoint,path)
            if objective<best:best=objective;torch.save(checkpoint,OUT/'actor_best.pt')
    saved=torch.load(OUT/'actor_best.pt',weights_only=True,map_location='cuda');actor.load_state_dict(saved['state_dict'])
    result=validate(actor,critic,validation,32);runtime.dump(OUT/'actor_validation.json',dict(status='PASS' if result['passed'] else 'FAILED',gate=GATE,**result,
        inference_time_joint_DP_updates=0,real_purchase_rows_used=0,peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2))
    if not result['passed']:raise RuntimeError('Raw value-conditioned actor failed validation; no decoder promotion.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--steps',type=int,default=16000);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    torch.set_num_threads(1);manifest=dict(status='RUNNING',started_utc=datetime.now(timezone.utc).isoformat(),stage='raw_actor',real_purchase_rows_used=0)
    runtime.dump(OUT/'actor_run_manifest.json',manifest)
    try:train(args.steps,args.resume);manifest['status']='RAW_ACTOR_VALIDATION_PASS'
    except BaseException as error:manifest.update(status='FAILED',error=str(error),traceback=traceback.format_exc());raise
    finally:manifest['finished_utc']=datetime.now(timezone.utc).isoformat();runtime.dump(OUT/'actor_run_manifest.json',manifest)


if __name__=='__main__':main()

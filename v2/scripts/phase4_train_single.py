"""Simulation-only single-product neural surrogate, CPU dry run, then GPU training."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import phase4_runtime as runtime
import numpy as np
import torch
from phase4_scenarios import generate,RANGES
from phase4_single import SingleValue,tensors,surrogate_policy

ROOT=runtime.ROOT;OUT=runtime.OUT;DATA=runtime.DATA
GATE=dict(mean_tv=.03,percentile95_tv=.10,refinement_steps=2,
    meaning='Average action-distribution TV <=3 percentage points and 95th-percentile <=10; every schedule class must pass.')


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def save_weights(path,network,**extra):
    pending=path.with_suffix('.pending');torch.save(dict(state_dict=network.state_dict(),width=network.width,
        architecture_version=network.architecture_version,**extra),pending);pending.replace(path)


def dataset(name,count,seed):
    DATA.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256((''.join(hashlib.sha256((ROOT/'scripts'/p).read_bytes()).hexdigest() for p in
        ('phase4_exact.py','phase4_scenarios.py'))+str(count)+':'+str(seed)).encode()).hexdigest()
    path=DATA/(name+'.npz');meta=DATA/(name+'_manifest.json')
    if path.exists() and meta.exists() and json.loads(meta.read_text())['fingerprint']==fingerprint:
        return dict(np.load(path,allow_pickle=False))
    wall=time.perf_counter();cpu=time.process_time()
    arrays,scenarios=generate(count,seed,lambda i,n:print(f'Exact {name}: {i}/{n}',flush=True))
    pending=path.with_suffix('.pending')
    with pending.open('wb') as source:np.savez_compressed(source,**arrays)
    pending.replace(path)
    runtime.dump(meta,dict(fingerprint=fingerprint,settings=count,seed=seed,source='phase4_exact.solve',
        wall_seconds=time.perf_counter()-wall,cpu_seconds=time.process_time()-cpu,real_purchase_rows_used=0,ranges=RANGES))
    runtime.dump(DATA/(name+'_scenarios.json'),scenarios)
    return arrays


def subset(data,indices):return {k:v[indices] for k,v in data.items()}


def loss(network,batch):
    policy,logs,value=surrogate_policy(network,batch,0)
    target=batch['target_policy'].double();valid=batch['state_valid'][:,None,:].expand(-1,3,-1)
    clean_logs=torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))
    target_logs=torch.log(torch.clamp(target,min=1e-30))
    kl=(target*(target_logs-clean_logs)).sum(dim=-1)[valid].mean()
    normalized=(value-batch['target_value'].double())/batch['context'][:,5,None,None]
    value_loss=torch.nn.functional.smooth_l1_loss(normalized[valid],torch.zeros_like(normalized[valid]))
    return kl+.2*value_loss


@torch.no_grad()
def accuracy(network,data,refinements=2,batch_size=32):
    values=[];kinds=[]
    for start in range(0,len(data['context']),batch_size):
        batch=subset(data,slice(start,start+batch_size));policy,_,_=surrogate_policy(network,batch,refinements)
        tv=.5*torch.abs(policy-batch['target_policy']).sum(dim=-1)
        valid=batch['state_valid'][:,None,:].expand_as(tv)
        score=(tv*valid).sum(dim=(1,2))/valid.sum(dim=(1,2))
        values.extend(score.cpu().tolist());kinds.extend(batch['context'][:,27:32].argmax(dim=1).cpu().tolist())
    values=np.asarray(values);kinds=np.asarray(kinds)
    metrics=dict(mean_tv=float(values.mean()),percentile95_tv=float(np.quantile(values,.95)),worst_setting_tv=float(values.max()))
    metrics['by_schedule']={name:dict(mean_tv=float(values[kinds==i].mean()),percentile95_tv=float(np.quantile(values[kinds==i],.95)),settings=int(np.sum(kinds==i)))
        for i,name in enumerate(('flat','case','all_units','incremental','pack')) if np.any(kinds==i)}
    metrics['passed']=metrics['mean_tv']<=GATE['mean_tv'] and metrics['percentile95_tv']<=GATE['percentile95_tv']
    metrics['passed']=metrics['passed'] and all(m['mean_tv']<=GATE['mean_tv'] and m['percentile95_tv']<=GATE['percentile95_tv'] for m in metrics['by_schedule'].values())
    return metrics


def cpu_dry_run():
    torch.set_num_threads(1);torch.manual_seed(471)
    small,_=generate(12,471);batch=tensors(small,'cpu');network=SingleValue(32)
    optimizer=torch.optim.Adam(network.parameters(),lr=.002)
    start=time.perf_counter()
    for _ in range(3):
        optimizer.zero_grad();objective=loss(network,batch);objective.backward();optimizer.step()
    probe={k:v.clone() for k,v in batch.items()};probe['context'].requires_grad_(True)
    policy,logs,_=surrogate_policy(network,probe,2)
    objective=(policy*torch.where(torch.isfinite(logs),logs,torch.zeros_like(logs))).sum();objective.backward()
    if not torch.isfinite(probe['context'].grad).all():raise RuntimeError('Decoder input gradients are not finite on CPU.')
    result=dict(status='PASS',settings=12,seconds=time.perf_counter()-start,gradient_check='finite after two differentiable policy-evaluation layers')
    runtime.dump(OUT/'single_cpu_dry_run.json',result);return small


def gpu_probe(small):
    if not torch.cuda.is_available():raise RuntimeError('CUDA PyTorch cannot access the authorized NVIDIA GPU.')
    torch.cuda.reset_peak_memory_stats();network=SingleValue(32).cuda();batch=tensors(small,'cuda')
    optimizer=torch.optim.Adam(network.parameters(),lr=.002);start=time.perf_counter()
    for _ in range(4):
        optimizer.zero_grad();objective=loss(network,batch);objective.backward();optimizer.step()
    torch.cuda.synchronize()
    result=dict(device=torch.cuda.get_device_name(),seconds=time.perf_counter()-start,
        peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_mb=torch.cuda.max_memory_reserved()/1024**2)
    if result['peak_reserved_mb']>torch.cuda.get_device_properties(0).total_memory/1024**2*.8:raise RuntimeError('Representative GPU probe exceeds the planned memory budget.')
    runtime.dump(OUT/'single_gpu_probe.json',result);del optimizer,network,batch;torch.cuda.empty_cache()


def train(epochs=150,count=4096,resume=False,defer_gate=False):
    OUT.mkdir(parents=True,exist_ok=True);runtime.require_phase3();torch.set_num_threads(1);torch.manual_seed(471)
    small=cpu_dry_run();gpu_probe(small)
    training=tensors(dataset('single_train',count,471),'cuda')
    validation=tensors(dataset('single_validation',512,9471),'cuda')
    network=SingleValue().cuda();optimizer=torch.optim.Adam(network.parameters(),lr=.001)
    checkpoint=OUT/'single_training.pt';first=0;history=[]
    if resume and checkpoint.exists() and torch.load(checkpoint,weights_only=True,map_location='cpu').get('architecture_version')==network.architecture_version:
        saved=torch.load(checkpoint,weights_only=True,map_location='cuda');network.load_state_dict(saved['state_dict']);optimizer.load_state_dict(saved['optimizer']);first=saved['epoch']
        if (OUT/'single_learning_curve.csv').exists():
            with (OUT/'single_learning_curve.csv').open(encoding='utf-8',newline='') as stream:history=list(csv.DictReader(stream))
    start=time.perf_counter();best=float('inf');successive=0;n=len(training['context'])
    for epoch in range(first,epochs):
        permutation=torch.randperm(n,device='cuda');total=0.
        for block in permutation.split(128):
            optimizer.zero_grad();objective=loss(network,subset(training,block))
            if not torch.isfinite(objective):raise RuntimeError('Nonfinite surrogate training objective.')
            objective.backward();torch.nn.utils.clip_grad_norm_(network.parameters(),10);optimizer.step();total+=float(objective.detach())
        if (epoch+1)%5==0 or epoch==0:
            pure=accuracy(network,validation,0);refined=accuracy(network,validation,2)
            record=dict(epoch=epoch+1,loss=total/math_ceil(n/128),pure_tv=pure['mean_tv'],refined_tv=refined['mean_tv'],refined_p95=refined['percentile95_tv'])
            history.append(record);print(json.dumps(record),flush=True);write_csv(OUT/'single_learning_curve.csv',history)
            score=refined['mean_tv']+refined['percentile95_tv']
            if score<best:best=score;save_weights(OUT/'single_best.pt',network,epoch=epoch+1,refinement_steps=2)
            save_weights(checkpoint,network,optimizer=optimizer.state_dict(),epoch=epoch+1,refinement_steps=2)
            successive=successive+1 if refined['passed'] else 0
            if successive>=3:break
    saved=torch.load(OUT/'single_best.pt',weights_only=True,map_location='cuda');network.load_state_dict(saved['state_dict']);network.eval()
    testing=tensors(dataset('single_test_v2',512,29471),'cuda')
    raw=accuracy(network,testing,0);refined=accuracy(network,testing,2)
    report=dict(status='PASS' if refined['passed'] else 'FAILED',gate=GATE,pure_neural=raw,refined=refined,
        training_settings=count,validation_settings=512,test_settings=512,epochs=saved['epoch'],
        architecture='EOQ/expected-price value baseline + smooth inventory-cycle network + exact cash costs + two differentiable policy-evaluation layers',
        real_purchase_rows_used=0,seconds=time.perf_counter()-start,peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2)
    runtime.dump(OUT/'single_v1.json',report)
    save_weights(OUT/'single_decoder.pt',network,refinement_steps=2,ranges=RANGES,v1_passed=refined['passed'])
    print(json.dumps(dict(single_v1=report['status'],mean_tv=refined['mean_tv'],p95_tv=refined['percentile95_tv'])),flush=True)
    if not refined['passed'] and not defer_gate:raise RuntimeError('Single-product V1 did not pass; decoder not frozen.')
    return report


def math_ceil(x):return int(np.ceil(x))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--epochs',type=int,default=150);parser.add_argument('--settings',type=int,default=4096);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();train(args.epochs,args.settings,args.resume)

"""End-to-end timing on disposable copies. Never starts the30000-update run."""
import argparse
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
import prepare_phase4_generalisation as data
from phase4_information_models import model
from phase4_history_batches import collate
from phase4_basket import take_world
from run_phase4_information_convergence import backward
from run_phase4_overfit_sweep import grad
from phase4_runout_product import RunoutProductPolicy
from hold_phase4_system_awake import SystemAwake


class Pool:
    def __init__(self):
        self.spec=json.loads((data.OUT/'inventory.json').read_text());self.cache=OrderedDict()
        self.training={j:[r for r in self.spec['training'] if r['products']==j] for j in (2,3)}
    def get(self,row):
        key=(row['role'],row['products'],row['seed'])
        if key not in self.cache:
            path=data.OUT/'policies'/f"{key[0]}_{key[1]}_{key[2]}.pt"
            self.cache[key]=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            if len(self.cache)>32:self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]
    def minibatches(self,rng,device,worlds=16,states=32):
        result={};chosen=[]
        for j in (2,3):
            records=[];selections=[]
            for index in rng.choice(len(self.training[j]),worlds,replace=False):
                row=self.training[j][int(index)];g=self.get(row);candidate=int(rng.integers(len(g['records'])))
                r=g['records'][candidate]
                ids=torch.as_tensor(rng.choice(len(r['stocks']),states,p=r['occupancy'].numpy()))
                records.append(r);selections.append(ids);chosen.append(dict(seed=row['seed'],products=j,candidate=candidate))
            result[j]=collate(records,selections,device)
        return result,chosen


def source():
    return dict(script_sha256=data.sha(__file__),inventory_sha256=data.sha(data.OUT/'inventory.json'),
                model_sha256=data.sha(data.rt.ROOT/'scripts/phase4_information_models.py'))


def cpu():
    pool=Pool();rng=np.random.default_rng(20270109);batch,chosen=pool.minibatches(rng,'cpu',worlds=2,states=3)
    actor,_=model('Bhead4');actor.zero_grad();start=time.perf_counter();rows=[]
    for j in (2,3):
        loss,tv=backward(actor,dict(batch=batch[j]),3)
        rows.append(dict(products=j,KL=loss,TV=tv))
    g=grad(actor)
    if not torch.isfinite(g).all():raise RuntimeError('Nonfinite full-pool CPU gradient')
    data.save_torch(data.OUT/'full_pool_cpu_fixture.pt',dict(batch=batch,gradient=g,rows=rows))
    result=dict(status='PASS',source=source(),seconds=time.perf_counter()-start,rows=rows,
                sampled_training_candidates=chosen,policy_storage='torch.load(mmap=True), exact float64 rows,32-world metadata LRU; no policy quantization',training_started=False)
    data.dump(data.OUT/'full_pool_cpu_check.json',result);print(json.dumps(result),flush=True)


@torch.no_grad()
def evaluate_record(actor,r,sample,device):
    ids=torch.tensor(sample['indices']['uniform']+sample['indices']['occupancy'])
    b=collate([r],[ids],device)
    for indexes in torch.arange(len(ids),device=device).split(32):
        dist=actor.distribution(take_world(b['world'],indexes),b['stock'][indexes],b['price'][indexes])
        logs=actor.log_prob(dist,b['actions'][None].expand(len(indexes),-1,-1))
        if not torch.isfinite(logs).any(-1).all():raise RuntimeError('Evaluation has no finite action')


def gpu():
    check=json.loads((data.OUT/'full_pool_cpu_check.json').read_text())
    if check['status']!='PASS' or check['source']!=source():raise RuntimeError('Current CPU full-pool check required')
    saved=torch.load(data.OUT/'full_pool_cpu_fixture.pt',map_location='cpu',weights_only=True)
    actor,_=model('Bhead4');actor=actor.cuda();actor.zero_grad();precision=[]
    for j in (2,3):
        b=saved['batch'][j];b={k:({n:v.cuda() for n,v in value.items()} if isinstance(value,dict) else value.cuda()) for k,value in b.items()}
        loss,tv=backward(actor,dict(batch=b),3);ref=next(x for x in saved['rows'] if x['products']==j)
        precision.append(dict(products=j,KL_error=abs(loss-ref['KL']),TV_error=abs(tv-ref['TV'])))
    relative=float((grad(actor).cpu()-saved['gradient']).norm()/saved['gradient'].norm())
    if relative>1e-4 or any(x['KL_error']>1e-5 for x in precision):raise RuntimeError('Full-pool CPU/GPU precision failure')
    pool=Pool();rng=np.random.default_rng(20270110);opt=torch.optim.Adam(actor.parameters(),lr=.001);timings=[]
    torch.cuda.reset_peak_memory_stats()
    for step in range(5):
        torch.cuda.synchronize();start=time.perf_counter();batches,chosen=pool.minibatches(rng,'cuda')
        torch.cuda.synchronize();load_seconds=time.perf_counter()-start;actor.zero_grad()
        for j in (2,3):backward(actor,dict(batch=batches[j]),32)
        for p in actor.parameters():
            if p.grad is not None:p.grad.mul_(.5)
        if not torch.isfinite(grad(actor)).all():raise RuntimeError('Nonfinite disposable timing gradient')
        opt.step();torch.cuda.synchronize()
        timings.append(dict(update=step+1,loading_collation_seconds=load_seconds,total_seconds=time.perf_counter()-start,training_candidates=chosen))
    peak=torch.cuda.max_memory_allocated()/2**20;reserved=torch.cuda.max_memory_reserved()/2**20
    # Time the actual fixed-sample evaluation path on size-spread training
    # worlds, not fresh-world accuracy. These timings select no architecture.
    baseline_path=data.rt.OUT/'posterior_kl_history/checkpoints/step_000400.pt'
    baseline_hash=data.sha(baseline_path);state=torch.load(baseline_path,map_location='cpu',weights_only=True)
    baseline=RunoutProductPolicy(state['width']).cuda();baseline.load_state_dict(state['state_dict']);baseline.eval();actor.eval()
    eval_rows=[]
    for j in (2,3):
        ordered=sorted(pool.training[j],key=lambda r:r['stocks_per_candidate']*r['candidates'])
        for index in np.linspace(0,len(ordered)-1,8).round().astype(int):
            row=ordered[int(index)];start_load=time.perf_counter();g=pool.get(row);candidate=len(g['records'])//2
            r=g['records'][candidate];sample=g['samples'][candidate];load=time.perf_counter()-start_load
            for name,network in [('head4',actor),('step400',baseline)]:
                torch.cuda.synchronize();start=time.perf_counter();evaluate_record(network,r,sample,'cuda');torch.cuda.synchronize()
                eval_rows.append(dict(products=j,model=name,seconds=time.perf_counter()-start,world_loading_seconds=load,
                                      seed=row['seed'],candidate=candidate))
    full=pool.spec['training']+pool.spec['fresh']+pool.spec['historical'];estimates={}
    for name in ['head4','step400']:
        estimates[name]=float(sum(np.mean([r['seconds'] for r in eval_rows if r['products']==j and r['model']==name])*sum(r['candidates'] for r in full if r['products']==j) for j in (2,3)))
    times=[x['total_seconds'] for x in timings];median=float(np.median(times));maximum=max(times)
    eval_cost=4*estimates['head4']+estimates['step400']
    result=dict(status='PASS',source=source(),head4_only=True,training_started=False,precision=precision,
                gradient_relative_error=relative,updates=30000,batch_worlds=32,batch_states=1024,microbatch_states=32,
                update_timings=timings,median_update_seconds=median,max_update_seconds=maximum,
                evaluation_timings=eval_rows,evaluation_pass_seconds=estimates,
                estimated_total_hours=(30000*median+eval_cost)/3600,
                estimate_using_slowest_sample_hours=(30000*maximum+eval_cost)/3600,
                GPU_peak_allocated_MiB=peak,GPU_peak_reserved_MiB=reserved,baseline_sha256=baseline_hash,
                limitations='Five disposable fresh training-pool minibatches;16 size-spread training-world evaluation samples. Cache/thermal/I-O variability and checkpoint overhead remain; estimates are not guarantees. No fresh-world accuracy used for choices.',
                report_before_start=bool(peak>=5800 or (30000*median+eval_cost)>24*3600),
                decision='Report preparation and WAIT for owner go-ahead. No training launched.')
    data.dump(data.OUT/'head4_full_pool_preflight.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('cpu','gpu'),required=True);args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    with SystemAwake():
        if args.stage=='cpu':cpu()
        else:gpu()

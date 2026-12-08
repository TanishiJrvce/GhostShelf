"""CPU fitting and measured training of the permitted two-runout extension."""
import argparse
import hashlib
import json
import time
import phase4_runtime as rt
import torch
import numpy as np
from phase4_runout_two import RunoutTwoPolicy
from phase4_runout_batch import update as batched
from train_phase4_runout import fixed,update as serial,assess
from stream_phase4_runout import DATA,sample_pool,selection
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'runout_actor/two_runouts'


def hashes():return {n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in
    ('train_phase4_runout_two.py','phase4_runout_two.py','phase4_runout_actor.py','phase4_runout_batch.py')}


def initial(device,stage):
    actor=RunoutTwoPolicy(64).to(device)
    path=OUT/'fit8_best.pt'
    if stage in ('probe','train') and path.exists():actor.load_state_dict(torch.load(path,weights_only=True,map_location=device)['state_dict'])
    else:actor.upgrade(torch.load(rt.OUT/'runout_actor/fit8_best.pt',weights_only=True,map_location=device)['state_dict'])
    return actor


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('dry','fit8','probe','train'),default='dry');ap.add_argument('--steps',type=int,default=1000)
    args=ap.parse_args();torch.set_num_threads(1);torch.manual_seed(650902);start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
    manifest=dict(status='RUNNING',stage=args.stage,source=hashes());rt.dump(OUT/(args.stage+'_manifest.json'),manifest)
    try:
        rng=np.random.default_rng(650902);device='cpu' if args.stage in ('dry','fit8') else 'cuda';actor=initial(device,args.stage);opt=torch.optim.Adam(actor.parameters(),lr=.001 if device=='cpu' else .0005)
        if args.stage in ('dry','fit8'):
            data=fixed();history=[];best=float('inf')
            if args.stage=='fit8':
                check=json.loads((OUT/'dry_manifest.json').read_text())
                if check['status']!='PASS' or check['source']!=hashes():raise RuntimeError('Run current two-runout CPU dry updates first.')
            for step in range(1,(3 if args.stage=='dry' else args.steps)+1):
                loss,pair,norm=serial(actor,data,opt,rng,'cpu',states=16 if args.stage=='dry' else 64)
                if step==1 or step%100==0 or step==args.steps:
                    score=assess(actor,data,'cpu');row=dict(step=step,score=score,kl=loss,seconds=time.perf_counter()-start)
                    history.append(row);rt.dump(OUT/(args.stage+'_history.json'),history)
                    saved=dict(state_dict=actor.state_dict(),width=64,version=actor.version,step=step,source=hashes())
                    save_torch(OUT/(args.stage+'_latest.pt'),saved)
                    if score['worst_tv']<best:best=score['worst_tv'];save_torch(OUT/(args.stage+'_best.pt'),saved)
                    print(json.dumps(dict(step=step,mean_tv=score['mean_tv'],worst_tv=score['worst_tv'],seconds=row['seconds'])),flush=True)
            manifest['best_worst_tv']=best
        else:
            cpu=json.loads((OUT/'dry_manifest.json').read_text())
            if cpu['status']!='PASS' or cpu['source']!=hashes():raise RuntimeError('Current CPU two-runout path has not passed.')
            torch.cuda.reset_peak_memory_stats()
            pool=json.loads((DATA/'pool/manifest.json').read_text());shards=pool['shards']
            if args.stage=='probe':
                records,pairs=sample_pool(shards,rng);loss,pair,norm=batched(actor,records,opt,rng,'cuda',states=32,matched=pairs)
                torch.cuda.synchronize();manifest.update(kl=loss,pair_loss=pair,gradient_norm=norm,states_per_world=32)
            else:
                check=json.loads((OUT/'probe_manifest.json').read_text())
                if check['status']!='PASS' or check['source']!=hashes():raise RuntimeError('Run the current GPU two-runout probe first.')
                valid=selection('cuda');best=float('inf');history=[];first=0
                if (OUT/'latest.pt').exists():
                    saved=torch.load(OUT/'latest.pt',weights_only=True,map_location='cuda')
                    if saved['source']!=hashes():raise RuntimeError('Preserve previous two-runout training before source changes.')
                    actor.load_state_dict(saved['state_dict']);opt.load_state_dict(saved['optimizer']);rng.bit_generator.state=saved['rng_state'];first=saved['step']
                    history=json.loads((OUT/'history.json').read_text());best=min(r['selection']['worst_tv'] for r in history)
                for step in range(first+1,args.steps+1):
                    pool=json.loads((DATA/'pool/manifest.json').read_text());shards=pool['shards']
                    records,pairs=sample_pool(shards,rng);loss,pair,norm=batched(actor,records,opt,rng,'cuda',states=32,matched=pairs)
                    if step==first+1 or step%100==0 or step==args.steps:
                        score=assess(actor,valid,'cuda');row=dict(step=step,kl=loss,pair_loss=pair,selection=score,worlds_per_size=len(shards)*16,seconds=time.perf_counter()-start)
                        history.append(row);rt.dump(OUT/'history.json',history)
                        saved=dict(state_dict=actor.state_dict(),width=64,version=actor.version,step=step,source=hashes(),optimizer=opt.state_dict(),rng_state=rng.bit_generator.state)
                        save_torch(OUT/'latest.pt',saved)
                        if score['worst_tv']<best:best=score['worst_tv'];save_torch(OUT/'best.pt',saved)
                        print(json.dumps(dict(step=step,mean_tv=score['mean_tv'],worst_tv=score['worst_tv'],pair_loss=pair,worlds_per_size=len(shards)*16,seconds=row['seconds'])),flush=True)
            manifest['peak_gpu_mb']=torch.cuda.max_memory_allocated()/1024**2
        manifest.update(status='PASS',seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
    except BaseException as e:manifest.update(status='FAILED',error=str(e));raise
    finally:rt.dump(OUT/(args.stage+'_manifest.json'),manifest)


if __name__=='__main__':main()

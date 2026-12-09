"""Locate CUDA faults synchronously at the failed shard boundary."""
import argparse,hashlib,json,time
import phase4_runtime as rt
import torch
import train_phase4_matched as trainer

ap=argparse.ArgumentParser();ap.add_argument('--device',default='cpu');ap.add_argument('--pairs',type=int,default=1);args=ap.parse_args()
torch.set_num_threads(1)
folder=rt.OUT/'matched_conditional_corrected/cuda_diagnosis';folder.mkdir(parents=True,exist_ok=True)
for name in ('latest.pt','best.pt','train_manifest.json'):
    source=folder.parent/name;target=folder/name
    if not target.exists():target.write_bytes(source.read_bytes())
saved=torch.load(folder/'latest.pt',weights_only=True,map_location='cpu')
if not all(bool(torch.isfinite(v).all()) for v in saved['state_dict'].values()):raise RuntimeError('Saved weights are not finite.')
print(json.dumps(dict(checkpoint_step=saved['step'],shard=saved['shard'],sha256=hashlib.sha256((folder/'latest.pt').read_bytes()).hexdigest())),flush=True)
events=[];start=time.perf_counter()
def wrap(name):
    original=getattr(trainer,name)
    def call(*a,**kw):
        event=dict(operation=name,event='begin',number=len(events),seconds=time.perf_counter()-start)
        if name=='complete_world':event['scenario']=repr(a[0])
        events.append(event);rt.dump(folder/(args.device+'_events.json'),events);print(json.dumps(event),flush=True)
        if args.device=='cuda':torch.cuda.synchronize()
        result=original(*a,**kw)
        if args.device=='cuda':torch.cuda.synchronize()
        events.append(dict(operation=name,event='complete',seconds=time.perf_counter()-start))
        return result
    setattr(trainer,name,call)
for name in ('complete_world','prepare_complete','control_target'):wrap(name)
try:
    trainer.generate(args.pairs,566091,args.device)
    rt.dump(folder/(args.device+'_result.json'),dict(status='PASS',seconds=time.perf_counter()-start,events=len(events)))
except BaseException as error:
    rt.dump(folder/(args.device+'_result.json'),dict(status='FAILED',error=str(error),events=len(events)));raise

import json,time,subprocess,sys,os,shutil
from pathlib import Path
import torch
import phase4_runtime as rt
from phase4_io import save_torch
from train_phase4_posterior_kl import sources
out=rt.OUT/'posterior_kl_history'
while json.loads((out/'cpu_manifest.json').read_text())['status']=='RUNNING':time.sleep(5)
assert json.loads((out/'cpu.json').read_text())['source']==sources()
assert json.loads((out/'cpu_manifest.json').read_text())['status']=='COMPLETE'
shutil.copy2(out/'probes/step_000200.json',out/'baseline200_before_stop_amendment.json')
env={**os.environ,'CUDA_LAUNCH_BLOCKING':'1'}
with (out/'stop_amendment_resume.log').open('a') as log:
 subprocess.run([sys.executable,str(rt.ROOT/'scripts/train_phase4_posterior_kl.py'),'--stage','probe'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
 old=torch.load(out/'latest.pt',weights_only=True,map_location='cpu');assert old['step']==275
 shutil.copy2(out/'latest.pt',out/'checkpoint275_before_stop_amendment.pt')
 migrated=dict(old);migrated['source']=sources();migrated['stop_rule_amendment']=json.loads((out/'stop_rule_amendment.json').read_text())
 save_torch(out/'resume_stoprule275.pt',migrated);check=torch.load(out/'resume_stoprule275.pt',weights_only=True,map_location='cpu')
 def equal(a,b):
  if isinstance(a,torch.Tensor):return torch.equal(a,b)
  if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
  if isinstance(a,(list,tuple)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
  return a==b
 for key in ('state_dict','optimizer','rng_state','torch_rng_state','cuda_rng_states'):assert equal(old[key],check[key]),key
 save_torch(out/'latest.pt',migrated)
 rt.dump(out/'stop_amendment_resume_verified.json',dict(status='PASS',resume_step=275,weights_optimizer_RNG_unchanged=True,source_only_migration=True))
 subprocess.run(['git','add','--',str(rt.ROOT/'scripts/train_phase4_posterior_kl.py'),str(rt.ROOT/'ACTIVE_BUILD.md'),str(out/'stop_rule_amendment.json'),str(out/'stop_amendment_resume_verified.json'),str(out/'cpu.json'),str(out/'probe.json')],check=True)
 subprocess.run(['git','commit','-m','Amend pre300 stopping rule and preserve verified275 resume'],check=True)
 subprocess.run([sys.executable,str(rt.ROOT/'scripts/push_phase4_code_backup.py')],check=True)
 subprocess.run([sys.executable,str(rt.ROOT/'scripts/train_phase4_posterior_kl.py'),'--stage','train','--resume'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)

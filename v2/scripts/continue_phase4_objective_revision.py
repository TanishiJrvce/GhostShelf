import hashlib,json,os,subprocess,sys,time
import phase4_runtime as rt
OUT=rt.OUT/'posterior_kl_history'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def preserve(stage):
 files=[OUT/(stage+'.json'),OUT/(stage+'_manifest.json'),rt.ROOT/'scripts/continue_phase4_objective_revision.py',rt.ROOT/'scripts/report_phase4_posterior_probes.py',rt.ROOT/'docs/phase4_posterior_revision.md']
 if stage=='cpu':files.extend([OUT/'loader_equivalence.json',rt.ROOT/'scripts/verify_phase4_probe_loader.py',rt.ROOT/'ACTIVE_BUILD.md',rt.ROOT/'PHASE4_CHECKPOINT.md'])
 if stage=='probe':files.append(OUT/'probes/step_000200.json')
 subprocess.run(['git','add','--',*[str(p) for p in files]],check=True)
 subprocess.run(['git','commit','-m',f'Preserve full156 fresh-Adam {stage} checks'],check=True)
 subprocess.run([sys.executable,str(rt.ROOT/'scripts/push_phase4_code_backup.py')],check=True)
def main():
 env={**os.environ,'CUDA_LAUNCH_BLOCKING':'1'};progress=dict(status='WAITING_CPU_RECHECK',gpu_training_started=False);rt.dump(OUT/'continuation.json',progress)
 try:
  while True:
   state=read(OUT/'cpu_manifest.json')
   if state.get('status')=='FAILED':raise RuntimeError(state.get('error','CPU check failed'))
   if state.get('status')=='COMPLETE' and read(OUT/'cpu.json').get('configuration',{}).get('full_fraction')==1.:break
   time.sleep(10)
  while not (OUT/'loader_equivalence.json').exists():time.sleep(5)
  equivalence=read(OUT/'loader_equivalence.json')
  if equivalence.get('status')!='PASS' or equivalence['loader_sha256']!=hashlib.sha256((rt.ROOT/'scripts/phase4_posterior_probes.py').read_bytes()).hexdigest():raise RuntimeError('Current loader baseline equivalence check required.')
  preserve('cpu')
  if not (rt.OUT/'runout_history_v2/owner_stop_record.json').exists():raise RuntimeError('Owner stop record missing')
  progress['status']='GPU_PREFLIGHT';rt.dump(OUT/'continuation.json',progress)
  with (OUT/'gpu_probe.log').open('a') as log:subprocess.run([sys.executable,str(rt.ROOT/'scripts/train_phase4_posterior_kl.py'),'--stage','probe'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  timing=read(OUT/'probe.json');preserve('probe');print(json.dumps(timing),flush=True)
  if timing['projected_hours_to400']>24:progress.update(status='WAITING_OWNER_PROJECTED_OVER24_HOURS',projected_hours=timing['projected_hours_to400']);return
  reporter_log=(OUT/'probe_reporter.log').open('a');reporter=subprocess.Popen([sys.executable,str(rt.ROOT/'scripts/report_phase4_posterior_probes.py')],env=env,stdout=reporter_log,stderr=subprocess.STDOUT)
  progress.update(status='TRAINING',gpu_training_started=True,reporter_pid=reporter.pid);rt.dump(OUT/'continuation.json',progress)
  with (OUT/'training_console.log').open('a') as log:subprocess.run([sys.executable,str(rt.ROOT/'scripts/train_phase4_posterior_kl.py'),'--stage','train'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
  progress['status']=read(OUT/'train_manifest.json')['status']
 except BaseException as error:progress.update(status='FAILED',error=str(error));raise
 finally:rt.dump(OUT/'continuation.json',progress)
if __name__=='__main__':main()

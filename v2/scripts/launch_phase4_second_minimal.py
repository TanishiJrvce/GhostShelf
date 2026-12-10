"""Owner-directed two-update preflight; only specified resource protections."""
import hashlib,json,os,subprocess,sys,time
from datetime import datetime,timezone
import phase4_runtime as rt
from launch_phase4_second_parallel import gpu,free_ram
OUT=rt.OUT/'posterior_kl_second_runout';CURRENT=rt.OUT/'posterior_kl_history'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def launch(stage):
 log=(OUT/f'{stage}_minimal_console.log').open('a')
 script="import sys,runpy;sys.path.insert(0,"+repr(str(rt.ROOT/'scripts'))+");from phase4_evaluation_journal import install;install();sys.argv="+repr([str(rt.ROOT/'scripts/train_phase4_posterior_kl_second.py'),'--stage',stage])+";runpy.run_path(sys.argv[0],run_name='__main__')"
 return subprocess.Popen([sys.executable,'-c',script],stdout=log,stderr=subprocess.STDOUT)
def supervise(p,stage):
 peak=0
 while p.poll() is None:
  free,total,used=gpu();ram=free_ram();peak=max(peak,used)
  original=read(CURRENT/'train_manifest.json')
  if ram<.75 or used>=5800 or original.get('status')=='FAILED':
   p.terminate();p.wait()
   rt.dump(OUT/'parallel_status.json',dict(status='PAUSED_SECOND_OWNER_RESOURCE_LIMIT',stage=stage,free_RAM_GiB=ram,GPU_used_MiB=used,original_status=original.get('status'),current_untouched=True));return None
  time.sleep(2)
 if p.returncode:raise RuntimeError(f'Second {stage} failed; inspect {stage}_minimal_console.log')
 return peak
def backup():
 subprocess.run(['git','add','--',str(rt.ROOT/'scripts/train_phase4_posterior_kl_second.py'),str(rt.ROOT/'scripts/launch_phase4_second_minimal.py'),str(OUT)],check=True)
 subprocess.run(['git','commit','-m','Launch second run with owner-approved minimal preflight and limits'],check=True)
 subprocess.run([sys.executable,str(rt.ROOT/'scripts/push_phase4_code_backup.py')],check=True)
def main():
 old=read(OUT/'cpu.json')
 trainer=rt.ROOT/'scripts/train_phase4_posterior_kl_second.py'
 rt.dump(OUT/'owner_minimal_preflight.json',dict(timestamp=datetime.now(timezone.utc).isoformat(),previous_trainer_sha256=old['source'][trainer.name],trainer_sha256=hashlib.sha256(trainer.read_bytes()).hexdigest(),reason='Owner authorizes retaining passed CPU and warm checks; changes only preflight update count, baseline reuse and source-guard provenance. Training math/configuration unchanged.',limits=dict(free_RAM_GiB=.75,GPU_used_MiB=5800,original_error=True),slowdown_limit=None,deadline_hold=False))
 p=launch('probe');rt.dump(OUT/'parallel_status.json',dict(status='PARALLEL_GPU_PREFLIGHT',pid=p.pid,current_untouched=True,owner_minimal=True))
 peak=supervise(p,'probe')
 if peak is None:return
 result=read(OUT/'probe.json');result['combined_GPU_peak_MiB']=peak
 rt.dump(OUT/'parallel_preflight.json',result)
 # Training starts before backup; git/network cannot delay GPU work.
 p=launch('train');rt.dump(OUT/'parallel_status.json',dict(status='SECOND_TRAINING',pid=p.pid,current_untouched=True,owner_minimal=True))
 while p.poll() is None and read(OUT/'train_manifest.json').get('status')!='RUNNING':time.sleep(1)
 if p.poll() is not None:raise RuntimeError('Second training failed at launch')
 log=(OUT/'reporter_console.log').open('a')
 subprocess.Popen([sys.executable,str(rt.ROOT/'scripts/report_phase4_second_probes.py')],stdout=log,stderr=subprocess.STDOUT)
 # Backup runs separately so the safety guard remains responsive.
 subprocess.Popen([sys.executable,__file__,'--backup'],stdout=(OUT/'launch_backup.log').open('a'),stderr=subprocess.STDOUT)
 supervise(p,'train')
if __name__=='__main__':
 try:
  if '--backup' in sys.argv:backup()
  else:main()
 except BaseException as e:
  rt.dump(OUT/'parallel_status.json',dict(status='FAILED',error=str(e),current_untouched=True));raise

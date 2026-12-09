"""Separate co-run preflight/launch. Never signals or edits the current run."""
import ctypes,json,math,os,statistics,subprocess,sys,time
from datetime import datetime,timedelta,timezone
import phase4_runtime as rt
OUT=rt.OUT/'posterior_kl_second_runout';CURRENT=rt.OUT/'posterior_kl_history';PY=sys.executable

def read(p):return json.loads(p.read_text()) if p.exists() else {}
def gpu():
 s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.total,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',');return [float(v) for v in s]
def free_ram():
 class M(ctypes.Structure):_fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','free','pt','pf','vt','vf','ex')]
 m=M();m.length=ctypes.sizeof(m);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.free/1024**3

def launch(stage,cap):
 # Only the SECOND process has a GPU allocator ceiling. Current is untouched.
 script="import torch,runpy,sys;sys.path.insert(0,"+repr(str(rt.ROOT/'scripts'))+");torch.cuda.set_per_process_memory_fraction("+str(cap)+");sys.argv="+repr([str(rt.ROOT/'scripts/train_phase4_posterior_kl_second.py'),'--stage',stage])+";runpy.run_path(sys.argv[0],run_name='__main__')"
 log=(OUT/f'{stage}_console.log').open('a');return subprocess.Popen([PY,'-c',script],env={**os.environ,'CUDA_LAUNCH_BLOCKING':'1'},stdout=log,stderr=subprocess.STDOUT)
def supervise(p,stage):
 peak=0.
 rows=[json.loads(v) for v in (CURRENT/'training_losses.jsonl').read_text().splitlines()]
 initial=len(rows);recent=rows[-24:]
 baseline={j:statistics.median(r['update_seconds'] for r in recent if r['history_products']==j) for j in (2,3)}
 while p.poll() is None:
  free,total,used=gpu();peak=max(peak,used)
  new=[json.loads(v) for v in (CURRENT/'training_losses.jsonl').read_text().splitlines()[initial:]]
  slow=any(len(times)>=2 and statistics.median(times[-4:])>1.5*baseline[j] for j in (2,3) for times in [[r['update_seconds'] for r in new if r['history_products']==j]])
  if slow:
   p.terminate();p.wait();rt.dump(OUT/'parallel_status.json',dict(status='PAUSED_SECOND_ORIGINAL_SLOWDOWN',stage=stage,baseline_seconds=baseline,current_untouched=True));return None
  if free_ram()<2 or free<384:
   # Stop only this reversible second process; saved checkpoints remain.
   p.terminate();p.wait();rt.dump(OUT/'parallel_status.json',dict(status='PAUSED_SECOND_RESOURCE_PRESSURE',stage=stage,free_RAM_GiB=free_ram(),free_GPU_MiB=free,current_untouched=True));return None
  time.sleep(5)
 if p.returncode:raise RuntimeError(f'Second {stage} failed; see its separate console/manifest.')
 return peak

def main():
 OUT.mkdir(parents=True,exist_ok=True);rt.dump(OUT/'parallel_status.json',dict(status='WAITING_CPU_AND_CURRENT_RESUME'))
 while read(OUT/'cpu_manifest.json').get('status')!='COMPLETE':
  if read(OUT/'cpu_manifest.json').get('status')=='FAILED':raise RuntimeError('Second CPU preflight failed.')
  time.sleep(10)
 while not (CURRENT/'stop_amendment_resume_verified.json').exists() or read(CURRENT/'train_manifest.json').get('status')!='RUNNING':time.sleep(10)
 free,total,used=gpu();cap=min(.5,max(0,(free-1024)/total))
 measured_peak=max(read(OUT/'cpu.json')['peak_cpu_mb']/1024,2001375232/1024**3)
 if cap*total<768 or free_ram()<measured_peak+2:
  rt.dump(OUT/'parallel_status.json',dict(status='HELD_INSUFFICIENT_PREFLIGHT_HEADROOM',current_untouched=True));return
 logpath=CURRENT/'training_losses.jsonl';initial_lines=len(logpath.read_text().splitlines());p=launch('probe',cap);rt.dump(OUT/'parallel_status.json',dict(status='PARALLEL_GPU_PREFLIGHT',pid=p.pid,current_untouched=True));peak=supervise(p,'probe')
 if peak is None:return
 preflight=read(OUT/'probe.json');current_probe=read(CURRENT/'probe.json')
 rows=[json.loads(v) for v in logpath.read_text().splitlines()[initial_lines:]]
 # Keep actual co-run production updates; no synthetic timings for current.
 by={j:[r['update_seconds'] for r in rows if r['history_products']==j] for j in (2,3)}
 if any(len(v)<2 for v in by.values()):
  rt.dump(OUT/'parallel_status.json',dict(status='HELD_INSUFFICIENT_CURRENT_TIMING_SAMPLES',counts={str(j):len(v) for j,v in by.items()}));return
 timing={str(j):dict(current=dict(median=statistics.median(by[j]),maximum=max(by[j]),updates=len(by[j])),second=dict(median=statistics.median(r['seconds'] for r in preflight['update_timings'] if r['products']==j),maximum=max(r['seconds'] for r in preflight['update_timings'] if r['products']==j))) for j in (2,3)}
 step=read(CURRENT/'progress.json')['step'];remain=max(0,400-step);hours_current=(remain*statistics.mean([timing[str(j)]['current']['median'] for j in (2,3)])+(math.ceil(remain/25)+4)*current_probe['baseline_probe_seconds'])/3600
 hours_second=preflight['projected_hours_to400'];now=datetime.now(timezone(timedelta(hours=5,minutes=30)));deadline=now.replace(hour=11,minute=0,second=0,microsecond=0)
 result=dict(status='PREFLIGHT_COMPLETE',timing=timing,current_step=step,projected_hours_current=hours_current,projected_hours_second=hours_second,current_projected_finish=(now+timedelta(hours=hours_current)).isoformat(),second_projected_finish=(now+timedelta(hours=hours_second)).isoformat(),deadline=deadline.isoformat(),combined_GPU_peak_MiB=peak,second_GPU_peak_allocated_MiB=preflight['peak_gpu_mb'],precision=preflight['precision'],current_untouched=True,second_allocator_fraction=cap)
 rt.dump(OUT/'parallel_preflight.json',result)
 subprocess.run(['git','add','--',str(rt.ROOT/'scripts/train_phase4_posterior_kl_second.py'),str(rt.ROOT/'scripts/phase4_posterior_probes_second.py'),str(rt.ROOT/'scripts/report_phase4_second_probes.py'),str(rt.ROOT/'scripts/check_phase4_second_warm.py'),str(rt.ROOT/'scripts/launch_phase4_second_parallel.py'),str(OUT)],check=True)
 subprocess.run(['git','commit','-m','Preserve separate second-runout parallel preflight'],check=True);subprocess.run([PY,str(rt.ROOT/'scripts/push_phase4_code_backup.py')],check=True);print(json.dumps(result),flush=True)
 if max(hours_current,hours_second)>(deadline-now).total_seconds()/3600:
  rt.dump(OUT/'parallel_status.json',dict(status='WAITING_OWNER_PROJECTED_AFTER1100',preflight=result));return
 p=launch('train',cap);rt.dump(OUT/'parallel_status.json',dict(status='SECOND_TRAINING',pid=p.pid,current_untouched=True))
 while read(OUT/'train_manifest.json').get('status')!='RUNNING' and p.poll() is None:time.sleep(2)
 reporter=(OUT/'reporter_console.log').open('a');subprocess.Popen([PY,str(rt.ROOT/'scripts/report_phase4_second_probes.py')],stdout=reporter,stderr=subprocess.STDOUT)
 supervise(p,'train')
if __name__=='__main__':
 try:main()
 except BaseException as error:rt.dump(OUT/'parallel_status.json',dict(status='FAILED',error=str(error),current_untouched=True));raise

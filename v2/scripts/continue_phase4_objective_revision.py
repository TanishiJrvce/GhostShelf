"""Sequential resource-aware launch: CPU PASS -> old400 stop -> GPU probe -> train.

Only launches the already validated entry points. A failed stage stops this
queue explicitly; it never bypasses precision, elapsed-cost, or stop-rule gates.
"""
import json,os,subprocess,sys,time
from pathlib import Path
import phase4_runtime as rt

OUT=rt.OUT/'posterior_kl_history'


def read(path):return json.loads(path.read_text()) if path.exists() else {}


def main():
    env=os.environ.copy();env['CUDA_LAUNCH_BLOCKING']='1'
    progress=dict(status='WAITING_CPU_PREFLIGHT',gpu_training_started=False)
    cache=None
    try:
        while True:
            check=read(OUT/'cpu_manifest.json')
            if check.get('status')=='FAILED':raise RuntimeError('CPU preflight failed: '+check.get('error','unknown'))
            if check.get('status')=='COMPLETE' and read(OUT/'cpu.json').get('status')=='PASS':break
            time.sleep(15)
        # Previous concurrent preflight/baseline jobs have finished; resume the
        # interrupted CPU target build from immutable completed world caches.
        log=(OUT/'full_cache_resume.log').open('a')
        cache=subprocess.Popen([sys.executable,str(rt.ROOT/'scripts/build_phase4_full_history_cache.py'),'--worlds','128'],cwd=rt.ROOT.parent,env=env,stdout=log,stderr=subprocess.STDOUT)
        progress.update(status='WAITING_PREVIOUS_SELECTION400',cache_pid=cache.pid);rt.dump(OUT/'continuation.json',progress)
        while not (rt.OUT/'runout_history_v2/owner_stop_after400.json').exists():
            failure=read(rt.OUT/'runout_history_v2/train_manifest.json')
            if failure.get('status')=='FAILED':raise RuntimeError('Previous GPU run failed before requested selection400.')
            if cache.poll() not in (None,0):raise RuntimeError('CPU full-history cache failed; inspect full_cache_resume.log.')
            time.sleep(15)
        progress['status']='GPU_PREFLIGHT';rt.dump(OUT/'continuation.json',progress)
        with (OUT/'gpu_probe.log').open('a') as log:
            subprocess.run([sys.executable,str(rt.ROOT/'scripts/train_phase4_posterior_kl.py'),'--stage','probe'],cwd=rt.ROOT.parent,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        progress.update(status='TRAINING',gpu_training_started=True);rt.dump(OUT/'continuation.json',progress)
        with (OUT/'training_console.log').open('a') as log:
            subprocess.run([sys.executable,str(rt.ROOT/'scripts/train_phase4_posterior_kl.py'),'--stage','train'],cwd=rt.ROOT.parent,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        progress.update(status=read(OUT/'train_manifest.json')['status'])
    except BaseException as error:
        progress.update(status='FAILED',error=str(error));raise
    finally:rt.dump(OUT/'continuation.json',progress)


if __name__=='__main__':main()

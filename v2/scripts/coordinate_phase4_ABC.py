"""Owner order A -> C CPU -> C sharedGPU -> B estimate; never trains."""
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone
from phase4_background_budget import resume

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/p4/head4_generalisation_30000'
OUT=RUN/'followup_ABC'


def save(name,v):
    p=OUT/name;t=p.with_suffix('.pending')
    with t.open('w') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())
    t.replace(p)


def wait_process(pid):
    api=ctypes.WinDLL('kernel32',use_last_error=True);api.OpenProcess.argtypes=[ctypes.c_uint,ctypes.c_int,ctypes.c_uint];api.OpenProcess.restype=ctypes.c_void_p
    h=api.OpenProcess(0x100000,False,pid)
    if not h:return
    try:
        api.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint];api.WaitForSingleObject.restype=ctypes.c_uint
        if api.WaitForSingleObject(h,0xffffffff)!=0:raise ctypes.WinError(ctypes.get_last_error())
    finally:api.CloseHandle.argtypes=[ctypes.c_void_p];api.CloseHandle(h)


def run(stage,args,gpu=False):
    save('status.json',dict(stage=stage,status='RUNNING',CPU_priority='IDLE',head4_unchanged=True,time_UTC=datetime.now(timezone.utc).isoformat()))
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1'}
    if gpu:env.pop('CUDA_VISIBLE_DEVICES',None)
    else:env['CUDA_VISIBLE_DEVICES']=''
    with (OUT/f'{stage}.stdout.log').open('a') as out,(OUT/f'{stage}.stderr.log').open('a') as err:
        subprocess.run([sys.executable,'-u',str(ROOT/'scripts/preflight_phase4_head4_full_objective.py'),*args],cwd=ROOT.parent,env=env,stdout=out,stderr=err,check=True)


def pause_seconds(pid):
    path=RUN/'requested_diagnostics/pause_intervals.jsonl'
    if not path.exists():return 0.
    total=0.
    for line in path.read_text().splitlines():
        r=json.loads(line)
        if r['PID']==pid and r['paused_UTC']:
            total+=(datetime.fromisoformat(r['resumed_UTC'])-datetime.fromisoformat(r['paused_UTC'])).total_seconds()
    return total


def main():
    OUT.mkdir(exist_ok=True)
    save('coordinator.json',dict(PID=os.getpid(),priority_order=['A','C_CPU','C_GPU','B_estimates'],training_authorized=False))
    try:
        if not (OUT/'A/prefixes/summary.json').exists():
            save('status.json',dict(stage='A',status='WAITING_FOR_EXISTING_PREFIX_WORKER',PID=5404));wait_process(5404)
        a=json.loads((OUT/'A/prefixes/summary.json').read_text());assert a['status']=='COMPLETE'
        save('A/timing_excluding_intentional_pause.json',dict(wall_seconds=a['seconds'],intentional_pause_seconds=pause_seconds(5404),active_wall_seconds=a['seconds']-pause_seconds(5404)))
        if not (OUT/'C/cpu_one_update_check.json').exists():run('C_cpu_check',['--stage','cpu','--one-update-check'])
        if not (OUT/'C/cpu_preflight.json').exists():run('C_cpu20',['--stage','cpu'])
        if not (OUT/'C/gpu_preflight.json').exists():run('C_gpu20',['--stage','gpu'],True)
        save('C/preflights_complete.json',dict(status='COMPLETE',training_started=False,GPU_time_provisional=True,unshared_retiming_required=True))
        save('status.json',dict(stage='B_estimates',status='RESUMING_EXISTING_PILOT',PID=17184))
        resume(17184);wait_process(17184)
        b=json.loads((OUT/'B/estimates.json').read_text());assert b['status']=='CPU_CHECK_PASS'
        paused=pause_seconds(17184)
        corrected={str(w['products']):dict(wall_seconds=w['seconds'],intentional_pause_seconds=paused if w['products']==3 else 0.,
                     active_wall_seconds=w['seconds']-(paused if w['products']==3 else 0.),bytes=w['bytes']) for w in b['policy_worlds']}
        save('B/active_time_estimates.json',dict(worlds=corrected,projected_active_policy_seconds=sum(x['active_wall_seconds']*1000 for x in corrected.values()),
           notes='Paused duration is recorded from native suspend/resume events, not treated as computation time. Bulk histories remain unapproved.'))
        save('status.json',dict(status='READY_TO_REPORT_A_B_C',stage='WAITING_FOR_ESTIMATES_REPORT_BEFORE_POLICY_BUILD',training_started=False,history_bulk_started=False))
    except BaseException as e:
        import traceback
        save('operational_error.json',dict(error=repr(e),traceback=traceback.format_exc(),head4_unchanged=True));raise


if __name__=='__main__':main()

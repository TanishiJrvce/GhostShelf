"""Event-driven recovery supervisor; no continuous process polling."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/p4/head4_generalisation_30000'


def now():return datetime.now(timezone.utc).isoformat()
def read(path):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return {}
def append(path,row):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
def dump(path,row):
    path.parent.mkdir(parents=True,exist_ok=True);pending=path.with_suffix('.pending')
    with pending.open('w',encoding='utf-8') as f:json.dump(row,f,indent=2);f.flush();os.fsync(f.fileno())
    pending.replace(path)
def low():
    api=ctypes.WinDLL('kernel32',use_last_error=True);api.GetCurrentProcess.restype=ctypes.c_void_p;api.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    if not api.SetPriorityClass(api.GetCurrentProcess(),0x40):raise ctypes.WinError(ctypes.get_last_error())
def find(script,extra=''):
    command=f"Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object {{ $_.CommandLine -like '*{script}*' -and $_.CommandLine -like '*{extra}*' }} | Select-Object -ExpandProperty ProcessId"
    result=subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',command],capture_output=True,text=True,creationflags=0x08000000)
    if result.returncode:raise RuntimeError('Cannot verify existing workers: '+result.stderr)
    return [int(x.strip()) for x in result.stdout.splitlines() if x.strip()]
def launch(script,arguments=(),cpu=False):
    tag=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');folder=OUT/'console';folder.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env['PYTHONPATH']=r'C:\Users\jtani\Downloads\POME_EL_v2\v2\.deps-phase4';env['OPENBLAS_NUM_THREADS']='1'
    if cpu:env['CUDA_VISIBLE_DEVICES']=''
    else:env.pop('CUDA_VISIBLE_DEVICES',None)
    with (folder/f'{script}_{tag}.stdout.log').open('w') as stdout,(folder/f'{script}_{tag}.stderr.log').open('w') as stderr:
        child=subprocess.Popen([sys.executable,'-u',str(ROOT/'scripts'/script),*arguments],cwd=ROOT.parent,env=env,stdout=stdout,stderr=stderr,creationflags=0x08000000|(0x40 if cpu else 0x20))
    append(OUT/'supervisor_events.jsonl',dict(time=now(),event='process_started',script=script,pid=child.pid,priority='IDLE' if cpu else 'NORMAL'))
    return child
def wait_existing(pid):
    api=ctypes.WinDLL('kernel32',use_last_error=True);api.OpenProcess.argtypes=[ctypes.c_uint,ctypes.c_int,ctypes.c_uint];api.OpenProcess.restype=ctypes.c_void_p
    api.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint];api.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=api.OpenProcess(0x00100000,False,pid)
    if handle:api.WaitForSingleObject(handle,0xFFFFFFFF);api.CloseHandle(handle)


def system_log():
    low()
    while True:
        result=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,creationflags=0x08000000)
        values=[x.strip() for x in result.stdout.strip().split(',')]
        row=dict(time=now(),event='five_minute_system_sample',gpu=dict(zip(['temperature_C','SM_clock_MHz','power_W','utilization_percent','memory_MiB'],values)),query_error=result.stderr.strip() if result.returncode else None,
                 progress=read(OUT/'progress.json'))
        append(OUT/'system_log.jsonl',row)
        if read(OUT/'manifest.json').get('status')=='COMPLETE' or (OUT/'stop.json').exists() or (OUT/'owner_stop.flag').exists():return
        time.sleep(300)


def main():
    p=argparse.ArgumentParser();p.add_argument('--system-log',action='store_true');args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.system_log:system_log();return
    api=ctypes.WinDLL('kernel32',use_last_error=True);api.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_wchar_p];api.CreateMutexW.restype=ctypes.c_void_p
    lock=api.CreateMutexW(None,False,'Local\\GhostShelfHead4TrainingSupervisor')
    if not lock:raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error()==183:return
    if (OUT/'stop.json').exists() or (OUT/'owner_stop.flag').exists():return
    if (OUT/'operational_error.json').exists():return
    bg=read(OUT/'background/status.json')
    if bg.get('status')!='COMPLETE' and not find('background_phase4_head4.py'):launch('background_phase4_head4.py',cpu=True)
    if read(OUT/'manifest.json').get('status')=='COMPLETE':return
    if not find('supervise_phase4_head4.py','--system-log'):launch('supervise_phase4_head4.py',['--system-log'],cpu=True)
    existing=find('train_phase4_head4_30000.py','--stage train')
    if len(existing)>1:raise RuntimeError('Duplicate training workers detected; report without killing either')
    if existing:
        append(OUT/'supervisor_events.jsonl',dict(time=now(),event='attached_existing_worker',pid=existing[0]));wait_existing(existing[0])
    while read(OUT/'manifest.json').get('status')!='COMPLETE':
        if (OUT/'stop.json').exists() or (OUT/'owner_stop.flag').exists():return
        worker=launch('train_phase4_head4_30000.py',['--stage','train']);dump(OUT/'supervisor.json',dict(status='ACTIVE',supervisor_PID=os.getpid(),worker_PID=worker.pid,time=now()))
        code=worker.wait();append(OUT/'supervisor_events.jsonl',dict(time=now(),event='worker_exited',pid=worker.pid,exit_code=code))
        if (OUT/'stop.json').exists():return
        if code==1:
            dump(OUT/'operational_error.json',dict(time=now(),status='REQUIRES_REPAIR',error='Python exception; inspect preserved stderr before retrying',worker_PID=worker.pid));return
        if read(OUT/'manifest.json').get('status')=='COMPLETE':break
        # Process termination is retried from the latest immutable save. This
        # is an event wait/backoff, not a polling loop or checkpoint selection.
        time.sleep(30)
    dump(OUT/'supervisor.json',dict(status='COMPLETE',time=now()))
    report=launch('report_phase4_head4_run.py',['--final'],cpu=True)
    if report.wait()!=0:
        dump(OUT/'operational_error.json',dict(time=now(),status='FINAL_REPORT_ERROR',error='Training completed; final reporter failed, inspect its saved stderr'));return
    subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',"Disable-ScheduledTask -TaskName 'GhostShelfHead4Recovery' -ErrorAction SilentlyContinue | Out-Null"],creationflags=0x08000000)


if __name__=='__main__':
    try:main()
    except BaseException as error:
        import traceback
        dump(OUT/'operational_error.json',dict(time=now(),status='SUPERVISOR_ERROR',error=repr(error),traceback=traceback.format_exc()))
        raise

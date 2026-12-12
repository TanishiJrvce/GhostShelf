"""Pause registered background processes when fixed head4 time budget is exceeded.

Never opens the training process for suspension. Five-minute native sleeps;
no busy polling, training-code changes, or adaptive timing-baseline changes.
"""
import argparse
import collections
import ctypes
import json
import os
import time
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/p4/head4_generalisation_30000'
OUT=RUN/'requested_diagnostics'
api=ctypes.WinDLL('kernel32',use_last_error=True)
api.OpenProcess.argtypes=[ctypes.c_uint,ctypes.c_int,ctypes.c_uint];api.OpenProcess.restype=ctypes.c_void_p
api.CloseHandle.argtypes=[ctypes.c_void_p]
api.GetProcessTimes.argtypes=[ctypes.c_void_p,*([ctypes.POINTER(ctypes.c_ulonglong)]*4)]
api.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint)]


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.pending')
    with temp.open('w') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
    temp.replace(path)


def creation(handle):
    values=[ctypes.c_ulonglong() for _ in range(4)]
    if not api.GetProcessTimes(handle,*[ctypes.byref(v) for v in values]):raise ctypes.WinError(ctypes.get_last_error())
    return values[0].value


def register(name,pid=None):
    if (OUT/'budget_pause.json').exists() and not (OUT/'budget_policy.json').exists():raise RuntimeError('Background work paused by owner timing budget; do not launch')
    pid=pid or os.getpid();handle=api.OpenProcess(0x1000,False,pid)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    try:record=dict(PID=pid,creation_FILETIME=creation(handle),name=name,paused=False)
    finally:api.CloseHandle(handle)
    dump(OUT/f'budget_workers/{pid}.json',record)


def resume(pid):
    path=OUT/f'budget_workers/{pid}.json';row=json.loads(path.read_text())
    if not row.get('paused'):return
    handle=api.OpenProcess(0x1800,False,pid)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    try:
        if creation(handle)!=row['creation_FILETIME']:raise RuntimeError('Refusing stale-PID resume')
        native=ctypes.WinDLL('ntdll');native.NtResumeProcess.argtypes=[ctypes.c_void_p];native.NtResumeProcess.restype=ctypes.c_long
        if native.NtResumeProcess(handle):raise RuntimeError('Background process resume failed')
        row['paused']=False;row['resumed_UTC']=datetime.now(timezone.utc).isoformat();dump(path,row)
        with (OUT/'pause_intervals.jsonl').open('a') as f:f.write(json.dumps(dict(PID=pid,paused_UTC=row.get('paused_UTC'),resumed_UTC=row['resumed_UTC'],name=row['name']))+'\n')
    finally:api.CloseHandle(handle)


def suspend_registered(one_only=False):
    main=json.loads((RUN/'supervisor.json').read_text())['worker_PID']
    native=ctypes.WinDLL('ntdll');native.NtSuspendProcess.argtypes=[ctypes.c_void_p];native.NtSuspendProcess.restype=ctypes.c_long
    records=[]
    policy=json.loads((OUT/'budget_policy.json').read_text()) if (OUT/'budget_policy.json').exists() else {}
    paths=list((OUT/'budget_workers').glob('*.json'))
    paths.sort(key=lambda p:policy.get('priorities',{}).get(json.loads(p.read_text())['name'],10),reverse=True)
    for path in paths:
        row=json.loads(path.read_text());pid=row['PID']
        if row.get('paused'):continue
        if pid in (main,os.getpid()):raise RuntimeError('Refusing to suspend training or budget guard')
        handle=api.OpenProcess(0x1800,False,pid)
        if not handle:continue
        try:
            exitcode=ctypes.c_uint()
            if not api.GetExitCodeProcess(handle,ctypes.byref(exitcode)):raise ctypes.WinError(ctypes.get_last_error())
            if exitcode.value!=259 or creation(handle)!=row['creation_FILETIME']:continue
            status=native.NtSuspendProcess(handle)
            if status:raise RuntimeError(f'Could not pause registered background PID{pid}, NTSTATUS{status}')
            row['paused']=True;row['paused_UTC']=datetime.now(timezone.utc).isoformat();dump(path,row);records.append(row)
            if one_only:break
        finally:api.CloseHandle(handle)
    return records


def main():
    p=argparse.ArgumentParser();p.add_argument('--register-pid',type=int);p.add_argument('--resume-pid',type=int);p.add_argument('--name');args=p.parse_args()
    if args.register_pid:register(args.name,args.register_pid);return
    if args.resume_pid:resume(args.resume_pid);return
    baseline=json.loads((OUT/'timing_guard_baseline.json').read_text());last=baseline['last_step']
    while True:
        progress=json.loads((RUN/'progress.json').read_text())
        if progress.get('status')=='COMPLETE':return
        policy=json.loads((OUT/'budget_policy.json').read_text()) if (OUT/'budget_policy.json').exists() else {}
        if (OUT/'budget_pause.json').exists() and not policy:return
        with (RUN/'updates.jsonl').open() as f:tail=list(collections.deque(f,maxlen=201))
        rows=[]
        for i,line in enumerate(tail):
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:
                if i!=len(tail)-1:raise
        rows=rows[-200:]
        if len(rows)==200 and rows[-1]['step']>=last+100:
            mean=sum(r['update_seconds'] for r in rows)/len(rows)
            target=policy.get('target_ratio',1.05);emergency=policy.get('emergency_ratio',target)
            record=dict(time_UTC=datetime.now(timezone.utc).isoformat(),first_step=rows[0]['step'],last_step=rows[-1]['step'],mean_seconds=mean,
                        baseline_seconds=baseline['mean_seconds'],ratio=mean/baseline['mean_seconds'],threshold=target,emergency_threshold=emergency)
            if mean>baseline['mean_seconds']*target:
                record['status']='ONE_LOW_PRIORITY_BACKGROUND_PAUSED' if policy else 'BACKGROUND_PAUSED'
                record['workers']=suspend_registered(one_only=bool(policy));record['automatic_resume']=False
                record['reason']='emergency15percent' if policy and mean>baseline['mean_seconds']*emergency else 'target_budget_exceeded'
                dump(OUT/'budget_pause.json',record)
            else:record['status']='WITHIN_BUDGET'
            with (OUT/'timing_budget_checks.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            dump(OUT/'timing_budget_status.json',record);last=rows[-1]['step']
            if record['status']=='BACKGROUND_PAUSED':return
        time.sleep(300)


if __name__=='__main__':main()

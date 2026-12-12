"""Serialize authorized idle-CPU diagnostics; no polling and no training access."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/p4/head4_generalisation_30000'
OUT=RUN/'requested_diagnostics'


def save(name,value):
    p=OUT/name;t=p.with_suffix('.pending')
    with t.open('w') as f:json.dump(value,f,indent=2);f.flush();os.fsync(f.fileno())
    t.replace(p)


def load(path):return json.loads(path.read_text())


def report():
    fresh=load(RUN/'fresh_recovery15000/summary.json');train=load(RUN/'aligned_training_tv/summary.json')
    if fresh['status']!='COMPLETE' or train['status']!='COMPLETE':raise RuntimeError('Diagnostics incomplete')
    lines=['# Fixed-checkpoint head4 diagnostics','','Diagnostic only. Frozen checkpoints400,7500,15000; final30000 training checkpoint remains the sole result. CPU only, IDLE priority. No new training, worlds or simulated histories.','',
      '## TV under the noise-calibration measure','','The exact weighting rule is equal distinct physically prefix-queried stock/price states per candidate, equal candidates per world and equal worlds. This differs from both uniform-all-stock samples and stationary-occupancy samples. Saved training histories have different original counts; per-world origins/counts are preserved. One probe world reconstructs its original contiguous156 trajectory from three saved52-week windows; its original simulation starts stationary. No new histories are generated.','',
      '| Checkpoint | Group | Noise-aligned TV | Occupancy TV | Uniform TV |','|---|---|---:|---:|---:|']
    for step in (400,7500,15000):
        label='step400' if step==400 else f'step_{step:06d}'
        old=load(RUN/f'evaluations/{label}/summary.json')['groups']
        for j in (2,3):
            for role,source in [('fresh',fresh),('training',train)]:
                tv=source['pooled'][str(j)][str(step)]['noise_aligned_TV'] if role=='fresh' else source['pooled'][str(j)][str(step)]
                g=old[f'{role}_J{j}'];lines.append(f"| {step} | {role}J{j} | {tv:.7f} | {g['occupancy']['mean_TV']:.7f} | {g['uniform']['mean_TV']:.7f} |")
    lines+=['','## K recovery on the same saved fresh histories','','Uniform joint K/usage candidate prior; uniform hidden starting-stock integration;8 histories/world x156 weeks. Coverage refers to the true simulated K, displacement/bias to exact posterior-mean K. The K grid is0–4 in0.5 steps, so intervals and boundary mass are discrete.','',
       '| J | Checkpoint | K RMS displacement | Signed bias | Coverage90 | Mean width | Exact coverage / width | K0 collapse histories |','|---|---|---:|---:|---:|---:|---|---:|']
    for j in ('2','3'):
        for step in ('400','15000'):
            d=fresh['pooled'][j][step];lines.append(f"| {j} | {step} | {d['RMS_displacement']:.6f} | {d['signed_bias']:+.6f} | {d['coverage90']:.4f} | {d['mean_width']:.6f} | {d['exact_coverage90']:.4f} / {d['exact_mean_width']:.6f} | {d['collapse_vs_exact_histories']} |")
    lines+=['','A collapse flag means neural posterior mass at K0 exceeds0.5 while exact mass at K0 is below0.1. Boundary modes and exactly-zero means are also retained separately rather than conflating them.','',
       '| J | World | Checkpoint | RMS displacement | Signed bias | Coverage90 | Width | Collapse / boundary-mode histories |','|---|---:|---:|---:|---:|---:|---|']
    for w in fresh['worlds']:
        for step in ('400','15000'):
            d=w['metrics'][step];lines.append(f"| {w['products']} | {w['seed']} | {step} | {d['RMS_displacement']:.6f} | {d['signed_bias']:+.6f} | {d['coverage90']:.3f} | {d['mean_width']:.4f} | {d['collapse_vs_exact_histories']} / {d['zero_boundary_mode_histories']} |")
    lines+=['','## Related completed reports','','- docs/phase4_head4_diagnostic15000.md: first five saved-output diagnostics, full16-world floor/tie/parameter comparison.','- docs/phase4_head4_prior_diagnostic.md: source priors and empirical distributions.','- docs/phase4_head4_prior_tests.md: menu-label resolution, world-clustered tests, conditional tie trajectories for all161 J3 worlds.','',
      'All checkpoint hashes, candidate results and per-history estimates/intervals are retained under fresh_recovery15000 and aligned_training_tv. No stopping, selection or training change follows from these diagnostics. Wait for owner direction after reporting.']
    (ROOT/'docs/phase4_head4_requested_diagnostics.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save('completion.json',dict(status='COMPLETE',time_UTC=datetime.now(timezone.utc).isoformat(),report='docs/phase4_head4_requested_diagnostics.md',
                              training_unchanged=True,final30000_is_result=True,CPU_only=True))


def main():
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);p.add_argument('--report-only',action='store_true');a=p.parse_args()
    api=ctypes.WinDLL('kernel32',use_last_error=True);api.GetCurrentProcess.restype=ctypes.c_void_p;api.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    if not api.SetPriorityClass(api.GetCurrentProcess(),0x40):raise ctypes.WinError(ctypes.get_last_error())
    OUT.mkdir(exist_ok=True)
    if a.report_only:report();return
    api.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_wchar_p];api.CreateMutexW.restype=ctypes.c_void_p
    mutex=api.CreateMutexW(None,False,'Local\\GhostShelfRequestedCPU15000Diagnostics')
    if ctypes.get_last_error()==183:return
    save('process.json',dict(PID=os.getpid(),priority='IDLE',CPU_only=True,time_UTC=datetime.now(timezone.utc).isoformat()))
    try:
        if not (RUN/'fresh_recovery15000/summary.json').exists():
            if not a.wait_pid:raise RuntimeError('Fresh recovery incomplete; inspect and resume that worker before this queue')
            api.OpenProcess.argtypes=[ctypes.c_uint,ctypes.c_int,ctypes.c_uint];api.OpenProcess.restype=ctypes.c_void_p
            handle=api.OpenProcess(0x100000,False,a.wait_pid)
            if not handle:raise ctypes.WinError(ctypes.get_last_error())
            save('status.json',dict(status='WAITING_FOR_EXISTING_FRESH_CPU_WORKER',PID=a.wait_pid))
            api.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint];api.WaitForSingleObject.restype=ctypes.c_uint
            if api.WaitForSingleObject(handle,0xffffffff)!=0:raise ctypes.WinError(ctypes.get_last_error())
            api.CloseHandle.argtypes=[ctypes.c_void_p];api.CloseHandle(handle)
        if not (RUN/'fresh_recovery15000/summary.json').exists():raise RuntimeError('Fresh worker exited without complete summary; inspect its stderr')
        if not (RUN/'aligned_training_tv/summary.json').exists():
            save('status.json',dict(status='RUNNING_ALIGNED_TRAINING_TV',CPU_only=True,priority='IDLE'))
            with (OUT/'aligned.stdout.log').open('a') as out,(OUT/'aligned.stderr.log').open('a') as err:
                subprocess.run([sys.executable,'-u',str(ROOT/'scripts/diagnose_phase4_aligned_training_tv.py')],cwd=ROOT.parent,stdout=out,stderr=err,check=True)
        report();save('status.json',dict(status='COMPLETE',CPU_only=True,priority='IDLE'))
    except BaseException as e:
        save('operational_error.json',dict(error=repr(e),traceback=traceback.format_exc(),CPU_only=True,training_unchanged=True))
        raise
    finally:
        api.CloseHandle.argtypes=[ctypes.c_void_p];api.CloseHandle(mutex)


if __name__=='__main__':main()

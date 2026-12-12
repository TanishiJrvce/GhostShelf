"""Wait on Windows directory events; suspend old C2 only AFTER timing completes.

The old sweep is not interrupted or edited. Its automatic calibration/preflight
is superseded by the owner's grouping/pair decision. No polling loop is used.
"""
import ctypes
import json
from pathlib import Path
import sys
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/p4/head4_generalisation_30000'
OUT=RUN/'followup_ABC/C2'


def main():
    pid=int(sys.argv[1]);api=ctypes.WinDLL('kernel32',use_last_error=True)
    api.OpenProcess.argtypes=[ctypes.c_uint,ctypes.c_int,ctypes.c_uint];api.OpenProcess.restype=ctypes.c_void_p
    api.CloseHandle.argtypes=[ctypes.c_void_p]
    api.GetProcessTimes.argtypes=[ctypes.c_void_p,*([ctypes.POINTER(ctypes.c_ulonglong)]*4)]
    api.FindFirstChangeNotificationW.argtypes=[ctypes.c_wchar_p,ctypes.c_int,ctypes.c_uint];api.FindFirstChangeNotificationW.restype=ctypes.c_void_p
    api.FindNextChangeNotification.argtypes=[ctypes.c_void_p];api.FindCloseChangeNotification.argtypes=[ctypes.c_void_p]
    api.WaitForMultipleObjects.argtypes=[ctypes.c_uint,ctypes.POINTER(ctypes.c_void_p),ctypes.c_int,ctypes.c_uint];api.WaitForMultipleObjects.restype=ctypes.c_uint
    process=api.OpenProcess(0x100000|0x1800,False,pid)
    if not process:raise ctypes.WinError(ctypes.get_last_error())
    notification=api.FindFirstChangeNotificationW(str(OUT),False,1)
    if notification in (None,ctypes.c_void_p(-1).value):raise ctypes.WinError(ctypes.get_last_error())
    record_path=RUN/f'requested_diagnostics/budget_workers/{pid}.json';record=json.loads(record_path.read_text())
    values=[ctypes.c_ulonglong() for _ in range(4)]
    if not api.GetProcessTimes(process,*[ctypes.byref(v) for v in values]) or values[0].value!=record['creation_FILETIME']:raise RuntimeError('Refusing stale C2 PID')
    target=OUT/'timing_summary.json';handles=(ctypes.c_void_p*2)(process,notification)
    try:
        while not target.exists():
            event=api.WaitForMultipleObjects(2,handles,False,0xffffffff)
            if event==0:
                if target.exists():break
                raise RuntimeError('Old C2 exited before finishing timings; inspect stderr')
            if event!=1:raise ctypes.WinError(ctypes.get_last_error())
            # Reset before checking path, so atomic renames cannot be missed.
            if not api.FindNextChangeNotification(notification):raise ctypes.WinError(ctypes.get_last_error())
        summary=json.loads(target.read_text())
        complete_cases=len(list(OUT.glob('timing_?_?_?.json')))
        allowed=summary['status']=='COMPLETE' or (summary['status']=='NO_HISTORY_COUNT_UNDER_TEN_MINUTES' and complete_cases==30)
        if not allowed:raise RuntimeError('Old timing sweep failed before closing30cases; inspect stderr')
        # The old raw wall-clock cutoff may include native suspension. Preserve
        # its status, never relabel it PASS. The new preflight has its own
        # pause-adjusted combined600s check before any optimizer movement.
        api.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_uint)]
        exit_code=ctypes.c_uint()
        if not api.GetExitCodeProcess(process,ctypes.byref(exit_code)):raise ctypes.WinError(ctypes.get_last_error())
        record=json.loads(record_path.read_text())
        if exit_code.value==259 and not record['paused']:
            native=ctypes.WinDLL('ntdll');native.NtSuspendProcess.argtypes=[ctypes.c_void_p];native.NtSuspendProcess.restype=ctypes.c_long
            if native.NtSuspendProcess(process):raise RuntimeError('Could not hold superseded C2 at timing boundary')
            record['paused']=True;record['paused_UTC']=datetime.now(timezone.utc).isoformat()
        record['superseded_after_timing']=True;record['pause_reason']='Owner added grouping/additive-pair measurements before calibration/preflight'
        record_path.write_text(json.dumps(record,indent=2))
        progress=json.loads((OUT/'progress.json').read_text())
        result=dict(status='OLD_SWEEP_COMPLETE_HELD_FOR_NEW_CHOICES',PID=pid,creation_FILETIME=values[0].value,
            time_UTC=datetime.now(timezone.utc).isoformat(),progress_at_boundary=progress,old_optimizer_updates_started=(OUT/'update_01.json').exists(),
            raw_timing_status=summary['status'],closed_timing_cases=complete_cases,process_already_exited=exit_code.value!=259,
            raw_limit_check_not_overridden=True,new_combined_pause_adjusted_check_required=True)
        if result['old_optimizer_updates_started']:raise RuntimeError('Old optimizer began before handoff; report, do not mix results')
        additions=OUT/'additions';additions.mkdir(exist_ok=True);(additions/'old_sweep_boundary.json').write_text(json.dumps(result,indent=2))
    finally:api.FindCloseChangeNotification(notification);api.CloseHandle(process)


if __name__=='__main__':main()

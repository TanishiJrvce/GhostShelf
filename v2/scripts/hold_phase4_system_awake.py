"""Correct explicit system/execution requests scoped to a live worker handle.

The active numerical worker's source hashes remain immutable. This helper
blocks in WaitForSingleObject (zero polling), then releases its requests.
POWER_REQUEST_TYPE: Display=0, System=1, Away=2, Execution=3.
"""
import argparse
import ctypes
import json
import os
from ctypes import wintypes
from pathlib import Path
from phase4_copy_keepawake import KeepAwake


class SystemAwake(KeepAwake):
    def __enter__(self):
        super().__enter__()
        try:
            if not self.api.PowerSetRequest(self.handle,1):raise ctypes.WinError(ctypes.get_last_error())
            self.active.append(1)
            if not self.api.PowerClearRequest(self.handle,0):raise ctypes.WinError(ctypes.get_last_error())
            self.active.remove(0)
        except BaseException:
            self.__exit__(None,None,None);raise
        self.record.update(explicit_request_types=dict(SystemRequired=1,ExecutionRequired=3),display_request=False,
            numerical_worker_modified=False,wait_method='Kernel WaitForSingleObject; no polling')
        return self


def main():
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int);p.add_argument('--check',action='store_true');args=p.parse_args()
    if args.check:
        with SystemAwake() as awake:print(json.dumps(dict(status='PASS',**awake.record)),flush=True)
        print(json.dumps(dict(cleanup='PASS',**awake.record)),flush=True);return
    if not args.pid:raise ValueError('Explicit live worker PID required')
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD];kernel.WaitForSingleObject.restype=wintypes.DWORD
    kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle.restype=wintypes.BOOL
    watched=kernel.OpenProcess(0x00100000,False,args.pid) # SYNCHRONIZE only; no injection/debug privileges.
    if not watched:raise ctypes.WinError(ctypes.get_last_error())
    path=Path(__file__).resolve().parents[1]/f'results/p4/projection_distillation/convergence_information/power_guard_{args.pid}.json'
    def write(value):
        pending=path.with_suffix('.pending');pending.write_text(json.dumps(value,indent=2),encoding='utf-8');pending.replace(path)
    try:
        with SystemAwake() as awake:
            record=dict(status='ACTIVE',worker_pid=args.pid,guard_pid=os.getpid(),**awake.record)
            write(record);print(json.dumps(record),flush=True)
            result=kernel.WaitForSingleObject(watched,0xFFFFFFFF)
            if result!=0:raise RuntimeError(f'Worker-handle wait failed: {result}')
        record.update(status='RELEASED',requests_released=awake.record['requests_released']);write(record)
    finally:kernel.CloseHandle(watched)


if __name__=='__main__':main()

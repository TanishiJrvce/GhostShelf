"""Suspend ONLY cache builder below2GiB free RAM; resume above2.5GiB.

Hysteresis prevents suspend/resume oscillation. Trainer never suspended.
Windows process handle pins identity rather than reusing a PID blindly.
"""
import argparse,ctypes,time
import phase4_runtime as rt

class Memory(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ('total','free','page_total','page_free','virtual_total','virtual_free','extended')]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pid',type=int,required=True);a=ap.parse_args()
    kernel=ctypes.windll.kernel32;kernel.OpenProcess.restype=ctypes.c_void_p
    handle=kernel.OpenProcess(0x0800|0x100000|0x1000,False,a.pid)
    if not handle:raise ctypes.WinError()
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
    suspend=ctypes.windll.ntdll.NtSuspendProcess;resume=ctypes.windll.ntdll.NtResumeProcess
    suspend.argtypes=resume.argtypes=[ctypes.c_void_p];paused=False
    try:
        while kernel.WaitForSingleObject(handle,0)==258:
            m=Memory();m.length=ctypes.sizeof(m)
            if not kernel.GlobalMemoryStatusEx(ctypes.byref(m)):raise ctypes.WinError()
            free=m.free/1024**3
            if not paused and free<2:
                if suspend(handle)!=0:raise RuntimeError('Could not suspend cache builder.')
                paused=True
            elif paused and free>=2.5:
                if resume(handle)!=0:raise RuntimeError('Could not resume cache builder.')
                paused=False
            rt.dump(rt.OUT/'posterior_kl_history/cache_ram_guard.json',dict(status='PAUSED_CACHE_LOW_RAM' if paused else 'CACHE_ALLOWED',free_GiB=free,cache_pid=a.pid,trainer_untouched=True))
            time.sleep(10)
    finally:
        if paused:resume(handle)
        kernel.CloseHandle.argtypes=[ctypes.c_void_p];kernel.CloseHandle(handle)

if __name__=='__main__':main()

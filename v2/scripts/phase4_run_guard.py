"""Scoped Windows sleep protection and cooperative shutdown-request veto.

Forced restarts/power loss cannot be vetoed. Durable checkpoints and logon
recovery remain necessary. No global Windows Update policy is changed.
"""
import ctypes
from ctypes import wintypes as w
import json
import os
import threading
from datetime import datetime,timezone
from hold_phase4_system_awake import SystemAwake


class RunGuard:
    def __init__(self,path):self.path=path;self.ready=threading.Event();self.error=None;self.hwnd=None
    def log(self,event,**fields):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.path.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),event=event,**fields))+'\n');f.flush();os.fsync(f.fileno())
    def window(self):
        try:
            user=ctypes.WinDLL('user32',use_last_error=True);kernel=ctypes.WinDLL('kernel32',use_last_error=True);self.user=user
            CALLBACK=ctypes.WINFUNCTYPE(ctypes.c_ssize_t,w.HWND,w.UINT,w.WPARAM,w.LPARAM)
            class WNDCLASS(ctypes.Structure):
                _fields_=[('style',w.UINT),('proc',CALLBACK),('clsExtra',ctypes.c_int),('wndExtra',ctypes.c_int),('instance',w.HINSTANCE),('icon',w.HANDLE),('cursor',w.HANDLE),('brush',w.HANDLE),('menu',w.LPCWSTR),('name',w.LPCWSTR)]
            user.DefWindowProcW.argtypes=[w.HWND,w.UINT,w.WPARAM,w.LPARAM];user.DefWindowProcW.restype=ctypes.c_ssize_t
            user.RegisterClassW.argtypes=[ctypes.POINTER(WNDCLASS)];user.RegisterClassW.restype=w.WORD
            user.CreateWindowExW.argtypes=[w.DWORD,w.LPCWSTR,w.LPCWSTR,w.DWORD,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,w.HWND,w.HMENU,w.HINSTANCE,w.LPVOID];user.CreateWindowExW.restype=w.HWND
            user.ShutdownBlockReasonCreate.argtypes=[w.HWND,w.LPCWSTR];user.ShutdownBlockReasonCreate.restype=w.BOOL
            user.ShutdownBlockReasonDestroy.argtypes=[w.HWND];user.DestroyWindow.argtypes=[w.HWND]
            user.PostMessageW.argtypes=[w.HWND,w.UINT,w.WPARAM,w.LPARAM];user.SendMessageW.argtypes=[w.HWND,w.UINT,w.WPARAM,w.LPARAM];user.SendMessageW.restype=ctypes.c_ssize_t
            kernel.GetModuleHandleW.argtypes=[w.LPCWSTR];kernel.GetModuleHandleW.restype=w.HMODULE
            @CALLBACK
            def proc(hwnd,msg,wp,lp):
                if msg==0x11:
                    self.log('shutdown_request_vetoed');return 0
                if msg==0x218 and wp in (4,7,18):self.log('pause' if wp==4 else 'resume',power_event=int(wp))
                if msg==0x10:user.ShutdownBlockReasonDestroy(hwnd);user.DestroyWindow(hwnd);return 0
                if msg==2:user.PostQuitMessage(0);return 0
                return user.DefWindowProcW(hwnd,msg,wp,lp)
            self.proc=proc;instance=kernel.GetModuleHandleW(None);name='GhostShelfRunGuard'+str(os.getpid())
            cls=WNDCLASS(0,proc,0,0,instance,None,None,None,None,name)
            if not user.RegisterClassW(ctypes.byref(cls)):raise ctypes.WinError(ctypes.get_last_error())
            hwnd=user.CreateWindowExW(0,name,'GhostShelf training checkpoint operation',0,0,0,0,0,None,None,instance,None)
            if not hwnd:raise ctypes.WinError(ctypes.get_last_error())
            self.hwnd=hwnd
            if not user.ShutdownBlockReasonCreate(hwnd,'GhostShelf training in progress; durable recovery is enabled.'):raise ctypes.WinError(ctypes.get_last_error())
            self.log('sleep_and_shutdown_guard_started',pid=os.getpid(),forced_shutdown_protected=False);self.ready.set();message=w.MSG()
            while user.GetMessageW(ctypes.byref(message),None,0,0)>0:user.TranslateMessage(ctypes.byref(message));user.DispatchMessageW(ctypes.byref(message))
        except BaseException as error:self.error=error;self.ready.set()
    def __enter__(self):
        self.awake=SystemAwake();self.awake.__enter__();self.thread=threading.Thread(target=self.window,daemon=True);self.thread.start()
        if not self.ready.wait(10) or self.error:
            self.awake.__exit__(None,None,None);raise RuntimeError(f'Windows run guard failed: {self.error}')
        return self
    def __exit__(self,*args):
        if self.hwnd:self.user.PostMessageW(self.hwnd,0x10,0,0)
        self.thread.join(5);self.awake.__exit__(*args);self.log('sleep_and_shutdown_guard_released')


if __name__=='__main__':
    from pathlib import Path
    with RunGuard(Path(__file__).resolve().parents[1]/'results/p4/head4_generalisation_30000/guard_check.jsonl') as guard:
        result=guard.user.SendMessageW(guard.hwnd,0x11,0,0)
        if result!=0:raise RuntimeError('Shutdown veto callback failed')
        print(json.dumps(dict(status='PASS',cooperative_shutdown_veto=True,system_awake=True,forced_shutdown_protected=False)))

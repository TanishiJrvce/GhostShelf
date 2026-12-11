"""Scoped Windows system/execution power requests; no power-plan changes."""
import ctypes
import os
from ctypes import wintypes


class KeepAwake:
    reason='GhostShelf authorized diagnostic runs in progress'
    def __enter__(self):
        if os.name!='nt':raise RuntimeError('This laptop keep-awake implementation requires Windows')
        class Detailed(ctypes.Structure):
            _fields_=[('module',wintypes.HMODULE),('id',wintypes.ULONG),('count',wintypes.ULONG),('strings',ctypes.POINTER(wintypes.LPWSTR))]
        class Reason(ctypes.Union):
            _fields_=[('simple',wintypes.LPWSTR),('detailed',Detailed)]
        class Context(ctypes.Structure):
            _fields_=[('version',wintypes.ULONG),('flags',wintypes.DWORD),('reason',Reason)]
        self.api=ctypes.WinDLL('kernel32',use_last_error=True)
        self.api.PowerCreateRequest.argtypes=[ctypes.POINTER(Context)];self.api.PowerCreateRequest.restype=wintypes.HANDLE
        self.api.PowerSetRequest.argtypes=[wintypes.HANDLE,ctypes.c_int];self.api.PowerSetRequest.restype=wintypes.BOOL
        self.api.PowerClearRequest.argtypes=[wintypes.HANDLE,ctypes.c_int];self.api.PowerClearRequest.restype=wintypes.BOOL
        self.api.CloseHandle.argtypes=[wintypes.HANDLE];self.api.CloseHandle.restype=wintypes.BOOL
        self.context=Context(0,1,Reason(simple=self.reason));self.handle=self.api.PowerCreateRequest(ctypes.byref(self.context));self.active=[]
        if not self.handle or self.handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
        try:
            for request in (0,3): # SystemRequired and ExecutionRequired (Modern Standby).
                if not self.api.PowerSetRequest(self.handle,request):raise ctypes.WinError(ctypes.get_last_error())
                self.active.append(request)
        except BaseException:
            self.__exit__(None,None,None);raise
        self.record=dict(system_required=True,execution_required=True,reason=self.reason,pid=os.getpid(),power_plan_modified=False)
        return self
    def __exit__(self,*args):
        failures=[]
        for request in reversed(self.active):
            if not self.api.PowerClearRequest(self.handle,request):failures.append(ctypes.get_last_error())
        if not self.api.CloseHandle(self.handle):failures.append(ctypes.get_last_error())
        self.active=[]
        if hasattr(self,'record'):self.record['requests_released']=not failures
        if failures and (not args or args[0] is None):raise RuntimeError(f'Power-request cleanup failed: {failures}')


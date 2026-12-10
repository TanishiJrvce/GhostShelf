"""CPU verification and bounded symmetric scaling; no neural evaluations."""
import json,time,ctypes
from dataclasses import replace
import phase4_runtime as rt
from phase4_exact import Item,Scenario,solve as joint_solve
from phase4_symmetric_exact import solve,labelled_policy
from launch_phase4_second_parallel import free_ram
import numpy as np

OUT=rt.OUT/'symmetric_exact_validation'
def memory():
 class Counters(ctypes.Structure):
  _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ('peakWS','WS','peakPaged','paged','peakNonpaged','nonpaged','pagefile','peakPagefile')]
 c=Counters();c.cb=ctypes.sizeof(c)
 function=ctypes.windll.psapi.GetProcessMemoryInfo
 function.argtypes=[ctypes.c_void_p,ctypes.POINTER(Counters),ctypes.c_ulong]
 if not function(ctypes.c_void_p(-1),ctypes.byref(c),c.cb):raise ctypes.WinError()
 return dict(peak_RSS_MiB=c.peakWS/1024**2,current_RSS_MiB=c.WS/1024**2)
def scenario(j,capacity=1.,kind='flat'):
 item=Item(capacity=capacity,usage=.5,prices=(1.,.85,1.1),line_cost=.05,holding_rate=.08,shortage_cost=20.,schedule=kind,breakpoint=1.,discount_fraction=.15,packs=((.5,.55),(1.,.9)))
 return Scenario((item,)*j,shared_order_cost=2.5,sigma=.2,beta=.999,price_transition=((.8,.1,.1),(.2,.7,.1),(.2,.1,.7)))
def main():
 rows=[];start=time.perf_counter()
 rt.dump(OUT/'manifest.json',dict(status='RUNNING',device='cpu',step2_started=False))
 for cap,kind in ((1.,'flat'),(2.,'all_units'),(1.,'pack')):
  for j in (2,3):
   s=scenario(j,cap,kind);m=solve(s);reference=joint_solve(s,tolerance=1e-11)
   policy=labelled_policy(m,reference);tv=float(np.max(abs(policy-reference['policy']).sum(-1)/2))
   if tv>=1e-8:raise RuntimeError(f'Failed symmetric verification J={j}, menu={kind}, TV={tv}')
   rows.append(dict(J=j,capacity=cap,menu=kind,max_policy_TV=tv,states=len(m['states']),macro_actions=len(m['src']),seconds=m['seconds'],**memory()))
   rt.dump(OUT/'verification.json',dict(status='PASS_SO_FAR',rows=rows))
 rt.dump(OUT/'verification.json',dict(status='PASS',rows=rows,threshold=1e-8))
 print(json.dumps(dict(verification='PASS',rows=rows)),flush=True)
 scaling=[]
 for j in (5,10,15,20):
  if free_ram()<1.5:
   rt.dump(OUT/'scaling.json',dict(status='STOPPED_LOW_RAM',rows=scaling,free_RAM_GiB=free_ram()));return
  m=solve(scenario(j));scaling.append(dict(J=j,stock_levels=3,states=len(m['states']),macro_actions=len(m['src']),seconds=m['seconds'],iterations=m['iterations'],bellman_residual=m['residual'],**memory()))
  rt.dump(OUT/'scaling.json',dict(status='RUNNING',rows=scaling))
 rt.dump(OUT/'scaling.json',dict(status='COMPLETE',rows=scaling,scope='Identical capacity1, usage0.5, three-stock-level, common three-regime flat-menu world. Not arbitrary heterogeneous markets or larger stock grids.'))
 rt.dump(OUT/'manifest.json',dict(status='COMPLETE',step1_verified=True,step2_started=False,seconds=time.perf_counter()-start))
 print(json.dumps(dict(scaling=scaling)),flush=True)
if __name__=='__main__':main()

"""Isolated CPU scaling. A timed-out/capped solve is never a passing result."""
import argparse,ctypes,json,math,os,subprocess,sys,time
from pathlib import Path
import phase4_runtime as rt
from launch_phase4_second_parallel import free_ram
OUT=rt.OUT/'symmetric_domain_scaling'
def rss(pid):
 class C(ctypes.Structure):_fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ('peak','ws','pp','p','pn','n','pf','ppf')]
 k=ctypes.windll.kernel32;k.OpenProcess.restype=ctypes.c_void_p;k.CloseHandle.argtypes=[ctypes.c_void_p]
 h=k.OpenProcess(0x410,False,pid)
 if not h:return None
 c=C();c.cb=ctypes.sizeof(c);f=ctypes.windll.psapi.GetProcessMemoryInfo;f.argtypes=[ctypes.c_void_p,ctypes.POINTER(C),ctypes.c_ulong]
 ok=f(h,ctypes.byref(c),c.cb);k.CloseHandle(h)
 return c.peak/1024**2 if ok else None
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--child',action='store_true');ap.add_argument('--capacity',type=int);ap.add_argument('--products',type=int);ap.add_argument('--menu');a=ap.parse_args()
 if a.child:
  from validate_phase4_symmetric_exact import scenario,memory
  from phase4_symmetric_exact import solve
  m=solve(scenario(a.products,a.capacity,a.menu),store_keys=False)
  rt.dump(OUT/f'{a.capacity}_{a.menu}_{a.products}.json',dict(status='PASS',capacity=a.capacity,menu=a.menu,J=a.products,stock_levels=2*a.capacity+1,states=len(m['states']),macro_actions=len(m['src']),seconds=m['seconds'],**memory()))
  return
 OUT.mkdir(parents=True,exist_ok=True);rows=[]
 previous=json.loads((OUT/'table.json').read_text()).get('rows',[]) if (OUT/'table.json').exists() else []
 completed={(r['capacity'],r['menu'],r['J']):r for r in previous}
 rt.dump(OUT/'manifest.json',dict(status='RUNNING',CPU_only=True,seconds_limit=600,memory_limit_MiB=4096,decoder_evaluation_started=False))
 for capacity in (2,3,4):
  levels=2*capacity+1;d=sum(int((capacity-l*.5)//1)+1 for l in range(levels))
  for menu in ('flat','all_units'):
   exceeded=False
   for j in (3,5,10,15,20):
    states=math.comb(j+levels-1,levels-1);edges=math.comb(j+d-1,d-1)
    # Mandatory live arrays alone exceed this lower bound; Python storage and
    # sparse factorization can require more. Never label an estimate a solve.
    lower=edges*120/1024**2
    row=dict(capacity=capacity,menu=menu,J=j,stock_levels=levels,states=states,macro_actions=edges,min_live_array_MiB=lower)
    target=OUT/f'{capacity}_{menu}_{j}.json'
    if (capacity,menu,j) in completed:
     prior=completed[(capacity,menu,j)];rows.append(prior)
     if prior['status'] in ('TIME_LIMIT','MEMORY_LIMIT','CPU_TRACK_PAUSED_TO_PRESERVE_GPU_RUN_RAM'):exceeded=True
     continue
    if target.exists():rows.append(json.loads(target.read_text()));continue
    if lower>4096:row.update(status='NOT_RUN_PROVEN_ARRAY_MEMORY_LIMIT')
    elif exceeded:row.update(status='NOT_RUN_AFTER_SMALLER_J_RESOURCE_LIMIT')
    else:
     log=(OUT/f'{capacity}_{menu}_{j}.log').open('a');start=time.monotonic();peak=0
     p=subprocess.Popen([sys.executable,__file__,'--child','--capacity',str(capacity),'--products',str(j),'--menu',menu],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
     reason=None
     while p.poll() is None:
      used=rss(p.pid)
      if used is not None:peak=max(peak,used)
      if peak>=4096:reason='MEMORY_LIMIT'
      if time.monotonic()-start>=600:reason='TIME_LIMIT'
      if free_ram()<1.:reason='CPU_TRACK_PAUSED_TO_PRESERVE_GPU_RUN_RAM'
      if reason:p.terminate();p.wait();break
      time.sleep(.5)
     if target.exists():row=json.loads(target.read_text())
     else:row.update(status=reason or 'FAILED',seconds=time.monotonic()-start,peak_RSS_MiB=peak,exit_code=p.returncode);exceeded=True
     log.close()
    rows.append(row);rt.dump(OUT/'table.json',dict(status='RUNNING',rows=rows));print(json.dumps(row),flush=True)
 rt.dump(OUT/'table.json',dict(status='COMPLETE',rows=rows))
 rt.dump(OUT/'manifest.json',dict(status='COMPLETE',CPU_only=True,decoder_evaluation_started=False))
if __name__=='__main__':main()

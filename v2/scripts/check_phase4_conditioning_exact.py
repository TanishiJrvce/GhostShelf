"""Low-priority single-thread CPU check against independent exact single-item DP.

Uses all stock states, all three regimes, and every complete menu listing on
each product of two fixed worlds. No fitted network or GPU evaluation.
"""
import ctypes,os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
k=ctypes.windll.kernel32;k.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
if not k.SetPriorityClass(ctypes.c_void_p(-1),0x4000):raise ctypes.WinError()
import json,time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_conditioned_runout import single_conditions
from phase4_exact import Scenario,Item,evaluate,logsumexp
OUT=rt.OUT/'projection_distillation'

def exact(w,item):
 c=w['context'][0,item].double().numpy();money=float(w['money'][0,item]);sigma=float(w['sigma'][0]);beta=float(w['beta'][0])
 q=w['quantities'][0,item].double().numpy();s=int(c[5]*2)+1;stock=np.arange(s)*.5
 available=stock[:,None]+q[None];physical=available<=c[5]+1e-8
 after=np.maximum(available-c[4],0);short=np.maximum(c[4]-available,0);after=np.where(physical,after,0)
 dest=np.rint(after*2).astype(int);cash=w['cash'][0,item].numpy();prices=c[15:18]*money
 cost=cash[:,None,:]+c[1]*money*(q>0)[None,None]+c[2]*prices[:,None,None]*after[None]+c[3]*money*short[None]
 valid=physical[None]&w['action_valid_by_regime'][0,item].numpy()[:,None,:]
 transition=w['transition'][0].double().numpy();transition/=transition.sum(-1,keepdims=True)
 mdp=dict(scenario=Scenario((Item(c[5],c[4],tuple(prices)),),0.,sigma,beta,tuple(map(tuple,transition))),cost=cost,next_indices=dest,price_transition=transition)
 def improve(v):
  logits=-(cost+beta*(transition@(v-v[0,0]))[:,dest])/sigma
  logs=np.where(valid,logits,-np.inf);logs-=logsumexp(logs,axis=-1)[:,:,None]
  return np.exp(logs),logs
 value=np.zeros((3,s))
 for iteration in range(100):
  policy,logs=improve(value);value=evaluate(mdp,policy,logs);updated,_=improve(value)
  if np.max(abs(updated-policy).sum(-1)/2)<1e-11:policy=updated;break
 else:raise RuntimeError('Independent exact policy iteration failed')
 p=(policy*(q>0)[None,None]).sum(-1);noorder=(policy*(q==0)[None,None]).sum(-1)
 # Separate NumPy absorbing-time solve, evaluated from exact policy.
 matrix=np.eye(3*s)
 for price in range(3):
  for state in range(s):
   destination=max(0,round(state-c[4]*2))
   for future in range(3):matrix[price*s+state,future*s+destination]-=noorder[price,state]*transition[price,future]
 cycles=np.linalg.solve(matrix,np.ones(3*s)).reshape(3,s)
 return p,cycles,np.broadcast_to(stock/c[4],(3,s)),iteration+1

def main():
 torch.set_num_threads(1);start=time.perf_counter();spec=json.loads((OUT/'target_worlds.json').read_text());rows=[]
 for world in spec['worlds'][:2]:
  g=torch.load(world['path'],weights_only=True,map_location='cpu');record=g['records'][len(g['records'])//2];w=record['world'];table=single_conditions(w).numpy()
  errors=dict(reorder_probability=0.,expected_cycle_weeks=0.,current_cover=0.)
  for j in range(3):
   p,t,h,it=exact(w,j);s=p.shape[1]
   for column,(name,value) in enumerate(zip(errors,(p,t,h))):errors[name]=max(errors[name],float(abs(table[0,j,:,:s,column]-value).max()))
  # Compiled independent value tables/context are FP32; compare to a new
  # FP64 exact solve and report actual errors, not machine-equality claims.
  if errors['reorder_probability']>1e-6 or errors['expected_cycle_weeks']>1e-5 or errors['current_cover']>1e-12:raise RuntimeError(json.dumps(errors))
  rows.append(dict(seed=world['seed'],products=3,regimes=3,all_real_stock_states=True,full_menu=True,max_errors=errors))
 result=dict(status='PASS',CPU_only=True,priority='BELOW_NORMAL',threads=1,worlds=rows,seconds=time.perf_counter()-start,reference='Independent NumPy exact soft-policy iteration using existing exact evaluate; independent absorbing-time linear solve',cycle_convention='Expected weeks THROUGH next reorder; immediate order counts1',tolerances=dict(reorder=1e-6,cycle=1e-5,cover=1e-12))
 rt.dump(OUT/'conditioning_exact_solver_cpu.json',result);print(json.dumps(result))
if __name__=='__main__':
 try:main()
 except BaseException as e:rt.dump(OUT/'conditioning_exact_solver_cpu.json',dict(status='FAILED',error=str(e),CPU_only=True));raise

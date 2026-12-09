"""Two-product stationary caches, queued after the three-product cache target."""
import json,hashlib,time
from dataclasses import replace,asdict
import numpy as np
import torch
import phase4_runtime as rt
from build_phase4_window_cache import sources
from phase4_history_data import independent_world,full_menus,primitive_cache
from phase4_complete_world import complete_world,prepare_complete
from phase4_batched_history_targets import batched_control
from phase4_window_history import stationary_joint,compact_windows
from phase4_io import save_torch
BASE_SEED=4540631

def cache_path(seed):
    spec=dict(seed=seed,products=2,source=sources(),version=1)
    digest=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    return rt.DATA/'history_windows_two_v2'/digest/'data.pt',spec

def build(seed):
    path,spec=cache_path(seed)
    if path.exists():return
    rng=np.random.default_rng(seed);base=independent_world(seed+2,2);menus=full_menus(base,0,rng)
    usages=np.arange(.5,base.items[0].capacity/2+.01,.5).tolist();costs=np.arange(0,4.01,.5).tolist()
    records=[];joints=[]
    for usage in usages:
        for start in range(0,len(costs),2):
            scenarios=[replace(base,items=(replace(base.items[0],usage=usage),)+base.items[1:],shared_order_cost=k) for k in costs[start:start+2]]
            compiled=[complete_world(s,menus,'cpu') for s in scenarios];models=[prepare_complete(w) for w,_ in compiled]
            targets,_=batched_control(models)
            for s,(w,meta),m,(policy,logs) in zip(scenarios,compiled,models,targets):
                columns=torch.nonzero(m['valid'].any((0,1)),as_tuple=False)[:,0];actions=m['actions'][columns]
                q=torch.stack([w['quantities'][0,k,actions[:,k]] for k in range(2)],-1)
                transition=w['transition'][0].double();transition/=transition.sum(-1,keepdim=True)
                r=dict(world=w,inventory=m['inventory'],physical_quantities=q,next_indices=m['next'][:,columns],transition=transition,teacher=policy[:,:,columns],teacher_logs=logs[:,:,columns],scenario=asdict(s),menus=menus)
                joint,_=stationary_joint(r);records.append(r);joints.append(joint)
    group=compact_windows(records,joints,int(rng.integers(len(records))),seed,(usages,costs),8);group['products']=2
    save_torch(path,primitive_cache(group));rt.dump(path.with_name('manifest.json'),dict(status='COMPLETE',spec=spec))

def main():
    torch.set_num_threads(1)
    while True:
        p=rt.OUT/'window_history/cache_build.json'
        if p.exists():
            d=json.loads(p.read_text())
            if d['status']=='FAILED':raise RuntimeError('Three-product cache failed; preserve queue.')
            if d.get('worlds_done',0)>=128:break
        time.sleep(10)
    for index in range(128):
        build(BASE_SEED+index)
        rt.dump(rt.OUT/'window_history/cache_two_build.json',dict(status='COMPLETE' if index==127 else 'RUNNING',worlds_done=index+1,worlds_total=128,device='cpu'))

if __name__=='__main__':main()

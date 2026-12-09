"""Free-phi capacity diagnostic on the original eight TRAINING fixtures.

For each state/minimum, iterative proportional fitting adds product-cover
potentials to the known baseline. Group masses are supplied by free G.
The resulting TV is a feasible-family error, NOT a certified minimum-TV
bound. Residuals/iterations are reported rather than silently assuming fit.
"""
import time
import numpy as np
import torch
import phase4_runtime as rt
from train_phase4_sequential import data
from phase4_sigma_batch import WorkspaceCache
from phase4_energy_actor import local_economics
from check_phase4_runout_feedback import project
from run_phase4_sigma_test import peak_memory_mb


def project_phi(target,logbase,cover,cycles=100):
    prediction=np.zeros_like(target);worst=0.;iterations=0
    for minimum in np.unique(cover.min(-1)):
        ids=np.flatnonzero(cover.min(-1)==minimum);p=target[ids];mass=p.sum()
        if mass==0:continue
        p=p/mass;logs=logbase[ids].copy();logs-=np.logaddexp.reduce(logs)
        marginals=[]
        for j in range(cover.shape[1]):
            _,inverse=np.unique(cover[ids,j],return_inverse=True)
            goal=np.bincount(inverse,weights=p,minlength=int(inverse.max())+1)
            marginals.append((inverse,goal))
        for iteration in range(1,cycles+1):
            for inverse,goal in marginals:
                for k,value in enumerate(goal):
                    selected=inverse==k
                    if value==0:logs[selected]=-np.inf
                    else:logs[selected]+=np.log(value)-np.logaddexp.reduce(logs[selected])
                logs-=np.logaddexp.reduce(logs)
            q=np.exp(logs)
            residual=max(float(abs(np.bincount(inv,weights=q,minlength=len(goal))-goal).max()) for inv,goal in marginals)
            if residual<1e-10:break
        prediction[ids]=mass*q;worst=max(worst,residual);iterations=max(iterations,iteration)
    if abs(prediction.sum()-target.sum())>1e-9:raise RuntimeError('Product-runout projection lost probability mass.')
    return float(abs(prediction-target).sum()/2),worst,iterations


def main():
    torch.set_num_threads(1);start=time.perf_counter();rng=np.random.default_rng(790631)
    covers=np.array([[0,0],[0,1],[1,0],[1,1]],float);base=rng.normal(size=4)
    known=np.array([.1,.2,.3,.4]);control=project_phi(known,base,covers)
    if control[0]>1e-8:raise RuntimeError('Known product-runout family projection failed.')
    cache=WorkspaceCache(data(),'cpu',256*1024**2);rows=[]
    for j in (2,3):
        for index in range(4):
            m=cache.get(j,index);local=local_economics(m['expanded'],m['stocks'],m['prices'])
            cover=(m['stocks'].double()[:,:,None]+local['quantities'])/m['expanded']['context'][:,:,4,None].double()
            selected=torch.stack([cover[:,i,m['actions'][:,i]] for i in range(j)],-1).numpy()
            logs=torch.log_softmax(m['base_logits'].masked_fill(~m['valid'],-torch.inf),-1).reshape(-1,m['a']).numpy()
            teacher=m['teacher'].reshape(-1,m['a']).numpy();valid=m['valid'].reshape(-1,m['a']).numpy()
            old=[];new=[]
            for p,l,h,v in zip(teacher,logs,selected,valid):
                old.append(project(p[v],l[v],h[v].min(-1)[:,None])[2])
                new.append(project_phi(p[v],l[v],h[v]))
            row=dict(products=j,original_training_setting=index+1,earliest_best_possible_mean_tv=float(np.mean(old)),
                product_phi_feasible_mean_tv=float(np.mean([r[0] for r in new])),
                largest_marginal_residual=max(r[1] for r in new),max_ipf_cycles=max(r[2] for r in new),
                note='Free state-specific potentials, not a neural fitting or recovery result. Phi error is feasible, not a lower bound.')
            rows.append(row);print(row,flush=True)
    rt.dump(rt.OUT/'history_training/runout_product_capacity_cpu.json',dict(status='COMPLETE',records=rows,
        control_tv=control[0],seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),final_worlds_used=False))


if __name__=='__main__':main()

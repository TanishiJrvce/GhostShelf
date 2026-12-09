"""Representative CPU filter equivalence, gradient and inference-score controls."""
import time
from dataclasses import replace
import phase4_runtime as rt
import numpy as np
import torch
from phase4_exact import Item,Scenario,solve
from calibrate_phase4_downstream import histories,likelihood
from phase4_history_objective import filter_plan,filtered_history,history_agreement,belief_agreement
from phase4_history_paths import stock_paths,path_history
from run_phase4_sigma_test import peak_memory_mb


def main():
    torch.set_num_threads(1);start=time.perf_counter()
    items=(Item(2,.5,(1.,.9,1.1),schedule='pack',packs=((1.,1.),(2.,1.7))),
           Item(2,.5,(1.,.9,1.1),schedule='incremental',breakpoint=1.,discount_fraction=.15))
    base=Scenario(items,1.,.2,price_transition=((.8,.1,.1),(.1,.8,.1),(.1,.1,.8)));errors=[];path_errors=[];last=None
    for j in (2,3):
        s=replace(base,items=items+((replace(items[1],usage=1.),) if j==3 else ()))
        m=solve(s);data,prices,_=histories(m,m['policy'],2,156,90312+j)
        plan=filter_plan(m,data,prices);p=torch.as_tensor(m['policy'],dtype=torch.float64)
        score,beliefs=filtered_history(p,plan)
        error=float(np.max(abs(score.numpy()-likelihood(m,m['policy'],data,prices))))
        if error>1e-9:raise RuntimeError('Differentiable and existing exact filters disagree.')
        errors.append(error)
        paths=stock_paths(m,data,prices);fast,fast_beliefs=path_history(p,paths)
        path_error=float(abs(fast-score).max());path_errors.append(path_error)
        if path_error>1e-9 or any(abs(fast_beliefs[t][1]-beliefs[t][1]).max()>1e-10 for t in beliefs):
            raise RuntimeError('Deterministic-path integration differs from normalized filtering.')
        if set(beliefs)!={13,52,156}:raise RuntimeError('History-prefix supervision is incomplete.')
        if any(abs(b.sum(-1)-1).max()>1e-12 for _,b in beliefs.values()):raise RuntimeError('Invalid filtered belief mass.')
        last=(m,plan,p,beliefs,paths)
    m,plan,p,exact_beliefs,paths=last
    # Perturb the policy without changing physical support; compare autograd
    # to an independent centered finite difference of the ENTIRE 156-week filter.
    perturb=torch.as_tensor(np.random.default_rng(7312).normal(size=p.shape),dtype=p.dtype)
    def objective(x):
        logs=torch.where(p>0,p.log(),-torch.inf)+x*perturb
        q=logs.softmax(-1);score,b=filtered_history(q,plan)
        return score.mean()+sum(belief_agreement(exact_beliefs[t][1],v[1]) for t,v in b.items())
    x=torch.tensor(.03,dtype=p.dtype,requires_grad=True);value=objective(x);value.backward()
    epsilon=1e-5;finite=float((objective(x.detach()+epsilon)-objective(x.detach()-epsilon))/(2*epsilon))
    gradient=float(x.grad);relative=abs(gradient-finite)/max(1.,abs(finite))
    if relative>1e-5:raise RuntimeError('Gradient through hidden-stock filtering disagrees with finite differences.')
    x2=torch.tensor(.03,dtype=p.dtype,requires_grad=True)
    q=(torch.where(p>0,p.log(),-torch.inf)+x2*perturb).softmax(-1)
    fast,fb=path_history(q,paths)
    fast_loss=fast.mean()+sum(belief_agreement(exact_beliefs[t][1],v[1]) for t,v in fb.items())
    fast_loss.backward();path_gradient_error=abs(float(x2.grad)-gradient)
    if path_gradient_error>1e-8:raise RuntimeError('Path and forward-filter gradients differ.')
    exact=torch.tensor([[-3.,-2.,-4.,-5.,-1.,-6.]],dtype=torch.float64)
    identity,_=history_agreement(exact,exact+7.,(2,3),([.5,1.],[0.,.5,1.]))
    wrong=(exact+torch.tensor([[0.,.2,-.1,.4,-.3,.5]])).requires_grad_()
    displaced,parts=history_agreement(exact,wrong,(2,3),([.5,1.],[0.,.5,1.]));displaced.backward()
    if abs(float(identity.detach()))>1e-12 or float(displaced.detach())<=0 or not torch.isfinite(wrong.grad).all():
        raise RuntimeError('Relative-likelihood training controls failed.')
    result=dict(status='PASS',world_product_counts=[2,3],weeks=156,histories_per_fixture=2,
        exact_filter_max_errors=errors,path_score_max_errors=path_errors,path_gradient_error=path_gradient_error,
        autograd=gradient,finite_difference=finite,gradient_relative_error=relative,
        offset_invariance_loss=float(identity),displaced_curve_loss=float(displaced.detach()),
        prefixes=[13,52,156],seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),
        scope='Filter/objective correctness only; no actor recovery or decoder accuracy pass.')
    rt.dump(rt.OUT/'history_training/cpu_filter_checks.json',result);print(result,flush=True)


if __name__=='__main__':main()

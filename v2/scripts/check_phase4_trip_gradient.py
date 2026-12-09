"""CPU finite-difference check for the discounted-trip training gradient."""
import json,time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_trip_response import discounted_trip_rate,response_loss
from check_phase4_trip_response import discounted_rate


def main():
    torch.set_num_threads(1);start=time.perf_counter();out=rt.OUT/'history_training'
    manifest=json.loads((out/'stream_cpu_32.json').read_text());data=torch.load(rt.ROOT/manifest['cache'],weights_only=True,map_location='cpu')
    record=data['groups'][0]['records'][0];base=record['teacher_logs']
    trip=(record['physical_quantities']>0).any(-1).double()[None,None]
    def calculate(x):return discounted_trip_rate(base+x*trip,record)
    x=torch.tensor(.03,dtype=torch.float64,requires_grad=True);value=calculate(x);value.backward()
    epsilon=1e-5;finite=float((calculate(x.detach()+epsilon)-calculate(x.detach()-epsilon))/(2*epsilon))
    gradient=float(x.grad);error=abs(gradient-finite)/max(1.,abs(finite))
    if error>1e-6:raise RuntimeError('Discounted-trip gradient differs from finite differences.')
    zero=discounted_trip_rate(base,record)
    ref={**record,'scenario':{**record['scenario'],'beta':float(record['world']['beta'][0])}}
    exact,_=discounted_rate(ref,base.exp().numpy());reference_error=abs(float(zero)-exact)
    if reference_error>1e-9:raise RuntimeError('Differentiable and NumPy trip calculations disagree.')
    target=torch.tensor([.3,.2,.1,.5,.4,.3],dtype=torch.float64)
    identity,_=response_loss(target,target,(2,3),([.5,1.],[0.,.5,1.]),.2)
    wrong=target.flip(0).requires_grad_();loss,parts=response_loss(wrong,target,(2,3),([.5,1.],[0.,.5,1.]),.2);loss.backward()
    if float(identity)!=0 or float(parts['monotonicity'].detach())<=0:raise RuntimeError('Trip-response loss controls failed.')
    result=dict(status='PASS',gradient=gradient,finite_difference=finite,gradient_relative_error=error,
        numpy_reference_error=reference_error,seconds=time.perf_counter()-start,
        scope='Loss/gradient correctness; not an actor response or recovery pass. Not yet used by the objective-only pilot.')
    rt.dump(out/'trip_gradient_cpu.json',result);print(result,flush=True)


if __name__=='__main__':main()

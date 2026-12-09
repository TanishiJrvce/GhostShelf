"""CPU underflow/regression/gradient checks of the exact log-belief loss."""
import time,argparse,json
import numpy as np
import torch
import phase4_runtime as rt
from phase4_logbeliefs import score_with_log_beliefs,log_belief_agreement
from phase4_observed_history import score_observations


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=ap.parse_args()
    torch.set_num_threads(1);start=time.perf_counter()
    if args.device=='cuda':
        if json.loads((rt.OUT/'extended_runout_history/logbelief_cpu_check.json').read_text())['status']!='PASS':raise RuntimeError('Pass CPU log-belief checks first.')
        torch.cuda.reset_peak_memory_stats()
    plan=dict(lookup=torch.tensor([[[1,2,3]]],dtype=torch.int32),alive=torch.ones((1,1,3),dtype=torch.bool),
              destinations={1:torch.tensor([[0,1,1]],dtype=torch.int32)})
    x=torch.tensor([-.1,-1000.,-1001.],dtype=torch.float64,device=args.device,requires_grad=True)
    score,f=score_with_log_beliefs(x,plan,(1,));old,prob=score_observations(x,plan,(1,))
    if not torch.equal(score,old) or not torch.equal(f[1][1],prob[1][1]):raise RuntimeError('Likelihood or probability output changed.')
    if f[1][1][0,1]!=0 or not bool(torch.isfinite(f[1][2][0,1])):raise RuntimeError('Underflow test does not exercise a finite log belief.')
    exact=torch.tensor([[.5,.5,0.]],dtype=torch.float64,device=args.device);loss=log_belief_agreement(exact,f[1][2]);loss.backward()
    actual=x.grad.clone();z=x.detach().clone().requires_grad_();logp=torch.log_softmax(z,0)
    reference=.5*(np.log(.5)-logp[0])+.5*(np.log(.5)-torch.logsumexp(logp[1:],0));reference.backward()
    if abs(float(loss.detach()-reference.detach()))>1e-10 or float(abs(actual-z.grad).max())>1e-10:
        raise RuntimeError('Stable belief KL or gradient differs from direct log-sum reference.')
    # Replay every candidate/prefix in the actual failed selection cohort.
    from phase4_runout_product import RunoutProductPolicy
    from phase4_runout_supervision import history_loss
    torch.manual_seed(410127);saved=torch.load(rt.OUT/'history_training/warm_start/runout.pt',weights_only=True,map_location='cpu')
    actor=RunoutProductPolicy(saved['width']).to(args.device);actor.load_state_dict(saved['state_dict'],strict=False)
    group=torch.load(rt.DATA/'extended_runout_history/selection/5185ff868f07d6ee/data.pt',weights_only=True,map_location='cpu')
    metrics,_,_=history_loss(actor,group,args.device,backward=True,chunk=32)
    if any(not bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Actual failed-cohort gradient is nonfinite.')
    result=dict(status='PASS',device=args.device,underflow_logbelief=float(f[1][2][0,1].detach()),underflow_probability=float(f[1][1][0,1].detach()),
        stable_kl=float(loss.detach()),gradient_error=float(abs(actual-z.grad).max()),likelihood_and_probability_unchanged=True,
        actual_failed_cohort_history_loss=metrics['history_loss'],actual_cohort_gradients_finite=True,seconds=time.perf_counter()-start)
    if args.device=='cuda':result['peak_gpu_mb']=torch.cuda.max_memory_allocated()/1024**2
    rt.dump(rt.OUT/'extended_runout_history'/('logbelief_'+args.device+'_check.json'),result);print(result,flush=True)


if __name__=='__main__':main()

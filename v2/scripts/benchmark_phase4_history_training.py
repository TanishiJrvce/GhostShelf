"""CPU-first exact-gradient/memory strategy check for both saved actor families."""
import argparse,time
import torch
import phase4_runtime as rt
from fit_phase4_history_fixture import fixture,RunoutPolicy,SequentialTripPolicy
from phase4_history_paths import stock_paths,path_history,path_log_history
from phase4_history_training import actor_log_table,accumulate_table_gradient
from run_phase4_sigma_test import peak_memory_mb


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',choices=['cpu','cuda'],default='cpu');args=ap.parse_args()
    torch.set_num_threads(1);start=time.perf_counter();output=rt.OUT/'history_training';rows=[]
    if args.device=='cuda':
        import json
        if json.loads((output/'table_gradient_cpu.json').read_text())['status']!='PASS':raise RuntimeError('Pass CPU path first.')
        torch.cuda.reset_peak_memory_stats()
    f=fixture(3);r=f['records'][0];m=r['model']
    record={k:m[k].cpu() if isinstance(m[k],torch.Tensor) else m[k] for k in ('world','stocks','prices','actions')}
    record['world']={k:v.cpu() for k,v in m['world'].items()}
    # Use the exact history observations already represented by the normalized
    # filter plans to reconstruct an equivalent deterministic-path plan.
    from calibrate_phase4_downstream import histories
    reference=r['reference'];data,prices,_=histories(reference,reference['policy'],2,156,220631)
    plan=stock_paths(reference,data,prices,args.device)
    for name,cls in (('runout',RunoutPolicy),('sequential',SequentialTripPolicy)):
        checkpoint=torch.load(output/'warm_start'/(name+'.pt'),weights_only=True,map_location=args.device)
        actor=cls(checkpoint['width']).to(args.device);actor.load_state_dict(checkpoint['state_dict'])
        # Tensor menus pad local action columns; the independent compiler
        # retains only actual compositions. Use the explicit identity map.
        logs=actor_log_table(actor,record,args.device).reshape(3,m['s'],m['a'])[:,:,r['columns']]
        ordinary,_=path_history(logs.exp(),plan);stable,_=path_log_history(logs,plan)
        error=float(abs(ordinary-stable).max().detach())
        loss=stable.mean();loss.backward()
        direct={k:p.grad.detach().clone() for k,p in actor.named_parameters() if p.grad is not None}
        actor.zero_grad()
        with torch.no_grad():leaf=actor_log_table(actor,record,args.device).detach().requires_grad_()
        score,_=path_log_history(leaf.reshape(3,m['s'],m['a'])[:,:,r['columns']],plan)
        score.mean().backward();accumulate_table_gradient(actor,record,leaf.grad,args.device)
        grad_error=max(float(abs(p.grad-direct[k]).max()) for k,p in actor.named_parameters() if k in direct)
        scale=max(1.,max(float(v.abs().max()) for v in direct.values()))
        if error>1e-8 or grad_error/scale>1e-5:raise RuntimeError('Recomputed history gradient differs from full autograd.')
        rows.append(dict(actor=name,history_logspace_error=error,max_parameter_gradient_error=grad_error,
                         relative_parameter_gradient_error=grad_error/scale))
    if args.device=='cuda':torch.cuda.synchronize()
    result=dict(status='PASS',device=args.device,seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),checks=rows)
    if args.device=='cuda':result.update(peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2,
                                        peak_gpu_reserved_mb=torch.cuda.max_memory_reserved()/1024**2)
    rt.dump(output/('table_gradient_'+args.device+'.json'),result);print(result,flush=True)


if __name__=='__main__':main()

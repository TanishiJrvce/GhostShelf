"""Owner-authorized diagnostic on a COPY only:64 fixed states,300 Adam steps."""
import argparse
import json
import time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_distillation_mechanics import OUT,sample,row_data,geom,load
from phase4_projection_distillation_loss import loss
from phase4_io import save_torch


def prepare():
    result=[]
    for meta in sample()['states']:
        world,target=row_data(meta)
        result.append((meta,world,target,geom(meta),torch.as_tensor(target['stock'],dtype=torch.float32)[None],torch.tensor([meta['price']])))
    return result


def update(actor,optimizer,data,weight):
    tick=time.perf_counter();optimizer.zero_grad()
    for meta,world,target,geometry,stock,price in data:
        value,_=loss(actor,world,stock,price,target)
        (weight*value/len(data)).backward()
    if not all(bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):raise RuntimeError('Nonfinite supervised-copy gradient')
    norm=sum(float(p.grad.double().square().sum()) for p in actor.parameters() if p.grad is not None)**.5
    optimizer.step()
    return dict(seconds=time.perf_counter()-tick,gradient_norm=norm)


@torch.no_grad()
def evaluate(actor,data,step):
    rows=[]
    for meta,world,target,geometry,stock,price in data:
        _,detail=loss(actor,world,stock,price,target)
        d=actor.distribution(world,stock,price);logs=actor.log_prob(d,geometry['valid_actions'][None])[0]
        if not bool(torch.isfinite(logs).all()):raise RuntimeError('Nonfinite copy policy')
        free=np.exp(np.asarray(geometry['free_logs']));p=logs.softmax(0).numpy()
        rows.append(dict(meta,**detail,TV_network_free=float(abs(p-free).sum()/2),
                         native_mass_error=abs(float(logs.exp().sum())-1.),K=float(world['shared'][0])))
    result=dict(step=step,G_RMSE_sigma=float(np.sqrt(np.mean([r['G_MSE'] for r in rows]))),
        phi_RMSE_sigma=float(np.sqrt(np.mean([r['phi_MSE'] for r in rows]))),
        mean_TV_network_free=float(np.mean([r['TV_network_free'] for r in rows])),
        max_native_mass_error=max(r['native_mass_error'] for r in rows),rows=rows)
    rt.dump(OUT/'overfit_copy'/f'evaluation_{step:06d}.json',result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('pilot','run'),required=True);args=parser.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');actor,state=load(0)
    settings=state['optimizer']['param_groups'][0]
    optimizer=torch.optim.Adam(actor.parameters(),lr=settings['lr'],betas=tuple(settings['betas']),eps=settings['eps'],
        weight_decay=settings['weight_decay'],amsgrad=settings['amsgrad'])
    weight=state['configuration']['global_supervised_weight'];data=prepare()
    config=dict(initial_checkpoint='projection_distillation/checkpoints/step_000000.pt',
        steps=300,states=64,tied=32,untied=32,loss='Only the unchanged gauge-fixed supervised loss',
        global_supervised_weight=weight,optimizer='Fresh Adam matching the normal saved optimizer settings',
        lr=settings['lr'],betas=settings['betas'],eps=settings['eps'],gradient_clipping=False,
        other_losses=False,CPU_only=True,production_changed=False,isolated_copy=True,
        metric_protocol='Equal-state G/phi MSE; TV normalizes enumerated native basket energies for diagnostics only and records raw mass residual')
    rt.dump(OUT/'overfit_copy/configuration.json',config)
    start=time.perf_counter()
    if args.stage=='pilot':
        timings=[update(actor,optimizer,data,weight) for _ in range(3)]
        result=dict(status='PASS',timings=timings,seconds=time.perf_counter()-start,
            projected_minutes_300=100*sum(t['seconds'] for t in timings)/60,production_changed=False)
        rt.dump(OUT/'overfit_cpu_pilot.json',result);print(json.dumps(result),flush=True);return
    check=json.loads((OUT/'overfit_cpu_pilot.json').read_text())
    if check['status']!='PASS':raise RuntimeError('CPU dry run required')
    if (OUT/'overfit_copy/checkpoint_000300.pt').exists():raise RuntimeError('Completed diagnostic copy already exists; preserve it')
    results=[evaluate(actor,data,0)]
    for step in range(1,301):
        detail=update(actor,optimizer,data,weight)
        rt.dump(OUT/'overfit_copy/progress.json',dict(status='RUNNING',step=step,**detail))
        if step in (50,100,300):
            results.append(evaluate(actor,data,step))
            save_torch(OUT/'overfit_copy'/f'checkpoint_{step:06d}.pt',dict(state_dict=actor.state_dict(),
                optimizer=optimizer.state_dict(),step=step,width=actor.width,configuration=config,torch_rng_state=torch.get_rng_state()))
            print(json.dumps({k:v for k,v in results[-1].items() if k!='rows'}),flush=True)
    result=dict(status='COMPLETE',results=results,configuration=config,seconds=time.perf_counter()-start)
    rt.dump(OUT/'overfit_copy/results.json',result)
    rt.dump(OUT/'overfit_copy/progress.json',dict(status='COMPLETE',step=300))


if __name__=='__main__':main()

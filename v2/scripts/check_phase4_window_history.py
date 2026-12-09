"""CPU-first batched planner, stationary-window filter and gradient contract."""
import argparse
import time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_complete_world import prepare_complete
from phase4_train_joint_value import control_target
from phase4_joint_value import soft_policy_from_table
from phase4_batched_history_targets import batched_control
from phase4_window_history import stationary_joint, compact_windows, window_loss, simulate_stationary, score_windows
from phase4_history_data import reference_from_record, primitive_cache
from phase4_observed_history import compile_observations
from phase4_runout_product import RunoutProductPolicy
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    output = rt.OUT/'window_history'
    start = time.perf_counter()
    if args.device == 'cuda':
        if not (output/'cpu.json').exists():
            raise RuntimeError('Run representative CPU window checks first.')
        if __import__('json').loads((output/'cpu.json').read_text())['status'] != 'PASS':
            raise RuntimeError('CPU window checks must pass before GPU work.')
        torch.cuda.reset_peak_memory_stats()
    fixture = torch.load(rt.OUT/'precision_verification/fixtures.pt', weights_only=True)
    group = next(g for g in fixture if g['products'] == 3)
    records = group['records']
    models = [prepare_complete({k:v.to(args.device) for k,v in r['world'].items()}) for r in records[:2]]
    with torch.no_grad():
        batched, _ = batched_control(models)
        errors = []
        for m,(p,logs) in zip(models, batched):
            v,_ = control_target(m)
            scalar,_,_ = soft_policy_from_table(m,v)
            errors.append(float((scalar-p).abs().max()))
    if max(errors) > 1e-7:
        raise RuntimeError('Batched control changes scalar target probabilities: '+str(errors))
    joints, stationary_checks = zip(*(stationary_joint(r) for r in records))
    windows = compact_windows(records, joints, 1, 610113, ([.5,1.], [0.,.5,1.]), paths=8)
    quantities, prices = simulate_stationary(records[1], joints[1], 8, 710113)
    forward_errors = []
    for record, joint, row in zip(records, joints, windows['records']):
        reference = reference_from_record(record)
        n, weeks, _ = quantities.shape
        states = len(reference['inventory'])
        prior = joint[prices[:,0]]/joint.sum(-1)[prices[:,0],None]
        alpha = np.full_like(prior,-np.inf)
        np.log(prior,out=alpha,where=prior>0)
        score = np.zeros(n)
        for week in range(weeks):
            for index in range(n):
                actions = np.flatnonzero((reference['quantities']==quantities[index,week]).all(-1))
                following = np.full(states,-np.inf)
                flow = alpha[index,:,None]+record['teacher_logs'].numpy()[prices[index,week]][:,actions]
                np.logaddexp.at(following, reference['next_indices'][:,actions].ravel(), flow.ravel())
                z = np.logaddexp.reduce(following)
                if np.isfinite(z):
                    score[index] += z
                    alpha[index] = following-z
                else:
                    score[index] = -np.inf
                    alpha[index] = following
        exact = row['exact'][52][0].numpy()
        if not np.array_equal(np.isfinite(exact),np.isfinite(score)):
            raise RuntimeError('Stationary prior support differs from independent forward filter.')
        finite = np.isfinite(score)
        forward_errors.append(float(abs(score[finite]-exact[finite]).max()) if finite.any() else 0.)
    if max(forward_errors)>1e-8:
        raise RuntimeError('Stationary-window scores differ from full-action forward filter.')
    saved = torch.load(rt.OUT/'extended_runout_history/checkpoints/resume_step_000200.pt', weights_only=True, map_location=args.device)
    actor = RunoutProductPolicy(saved['width']).to(args.device)
    actor.load_state_dict(saved['state_dict'])
    loss, detail = window_loss(actor, windows, args.device, backward=True)
    gradients = [p.grad for p in actor.parameters() if p.grad is not None]
    if not gradients or not all(bool(torch.isfinite(g).all()) for g in gradients):
        raise RuntimeError('Stationary-window gradient is absent or nonfinite.')
    optimizer = torch.optim.Adam(actor.parameters(),lr=1e-4)
    # Test the stronger three-product history weight without changing the
    # two-product objective or the production optimizer learning rate.
    for parameter in actor.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(2.)
    torch.nn.utils.clip_grad_norm_(actor.parameters(),10)
    optimizer.step()
    with torch.no_grad():
        after,_ = window_loss(actor, windows, args.device)
    if not float(after.detach()) < float(loss.detach()):
        raise RuntimeError('Representative weighted history update did not lower its own loss.')
    save_torch(output/'cpu_fixture.pt', primitive_cache(windows)) if args.device=='cpu' else None
    result = dict(status='PASS',device=args.device,batched_probability_error=max(errors),forward_loglikelihood_error=max(forward_errors),
                  loss_before=float(loss.detach()),loss_after=float(after.detach()),finite_gradients=True,
                  base_histories=8,correlated_windows=24,window_weeks=52,stationary_checks=stationary_checks,
                  seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),
                  scope='Numerical/resource contract and one diagnostic update; not a recovery accuracy pass')
    if args.device=='cuda':
        result['peak_gpu_mb']=torch.cuda.max_memory_allocated()/1024**2
    rt.dump(output/(args.device+'.json'),result)
    print(result,flush=True)


if __name__=='__main__':
    main()

"""Owner's eight-world, policy-only, sigma-unit shared-critic experiment.

One model sees 32 balanced world draws per optimizer step. Identical draws are
coalesced exactly; all states/actions of all eight fixed worlds contribute.
No value-level pretraining or inference-time joint DP is performed.
"""
import argparse
import ctypes
import hashlib
import json
import time
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import phase4_runtime as runtime
import numpy as np
import torch
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_joint import prepare, as_numpy_policy
from phase4_exact import solve
from phase4_joint_value import soft_policy_from_table
from phase4_train_joint_value import control_target
from phase4_sigma_critic import SigmaCritic, cache_table, effect_table, value_table

OUT = runtime.OUT/'sigma_policy_test'
SEED = 97314


def fingerprint():
    files = ('phase4_sigma_critic.py', 'run_phase4_sigma_test.py', 'phase4_joint_value.py',
             'phase4_value_worlds.py', 'phase4_worlds.py', 'phase4_joint.py', 'phase4_single.py',
             'phase4_basket.py', 'phase4_exact.py', 'phase4_scenarios.py', 'phase4_train_joint_value.py')
    return {name: hashlib.sha256((runtime.ROOT/'scripts'/name).read_bytes()).hexdigest() for name in files}


def peak_memory_mb():
    class Counters(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)]+[
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize', 'QuotaPeakPagedPoolUsage',
                'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage', 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    counters = Counters(); counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.windll.kernel32; kernel.GetCurrentProcess.restype = ctypes.c_void_p
    function = ctypes.windll.psapi.GetProcessMemoryInfo
    function.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong)
    if not function(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise OSError('Unable to measure CPU peak working set.')
    return counters.PeakWorkingSetSize/1024**2


def make_workspaces(device='cpu'):
    settings = [(j, index, s) for j in (2, 3)
                for index, s in enumerate(scenarios(5, j, 107314+j, small=True)) if index in (1, 2, 3, 4)]
    result = []; metadata = []
    for j, index, scenario in settings:
        m = prepare(value_world([scenario], device, baseline='surrogate'))
        target, iterations = control_target(m)
        teacher, teacher_logs, _ = soft_policy_from_table(m, target)
        reference = solve(scenario)
        mapped, _ = as_numpy_policy(m, teacher, scenario)
        oracle_tv = float(np.abs(mapped-reference['policy']).sum(-1).mean()/2)
        if oracle_tv > 1e-5:
            raise RuntimeError('Own simulator planner disagrees with independent reference: '+str(oracle_tv))
        cached = cache_table(m)
        # Exact training stocks/usage lie on the half-unit grid. Retaining just
        # the nonzero corner is an identity, checked before releasing the rest.
        if not all(bool(torch.all(weight == 0)) for weight in m['weights'][1:]):
            raise RuntimeError('Cannot compact off-grid transition weights.')
        m.pop('corners'); m.pop('weights')
        with torch.no_grad():
            _, _, base_q = soft_policy_from_table(m, cached['base'])
        m.update(cached=cached, teacher=teacher.detach(), base_logits=(-base_q/cached['sigma']).detach(),
                 entropy=-(teacher*torch.where(torch.isfinite(teacher_logs), teacher_logs, 0)).sum(-1).mean().detach(),
                 reference=torch.tensor(reference['policy'], device=device))
        lookup = {tuple(row): a for a, row in enumerate(m['actions'].tolist())}
        m['reference_indices'] = [lookup[tuple(row)] for row in reference['action_indices']]
        target_effect = (target-cached['base'])/cached['sigma']
        metadata.append(dict(products=j, training_index=index, scenario=asdict(scenario),
            planner_iterations=iterations, planner_reference_tv=oracle_tv,
            true_effect_sigma_abs_p95=float(target_effect.abs().quantile(.95)),
            true_effect_sigma_abs_max=float(target_effect.abs().max()), stock_states=m['s'], joint_actions=m['a']))
        result.append(m)
    runtime.dump(OUT/'fixed_worlds.json', metadata)
    return result


def policy(critic, m):
    # sigma cancels analytically in the learned continuation contribution.
    effect = effect_table(critic, m['cached'])
    future = effect[:, m['next']]
    transition = m['world']['transition'][0].double()
    transition = transition/transition.sum(-1, keepdim=True)
    logits = m['base_logits']-m['world']['beta'][0].double()*torch.einsum('rt,tsa->rsa', transition, future)
    logs = torch.log_softmax(logits.masked_fill(~m['valid'], -torch.inf), -1)
    return logs.exp(), logs


@torch.no_grad()
def assess(critic, workspaces):
    rows = []
    for index, m in enumerate(workspaces):
        p, _ = policy(critic, m)
        tv = (p-m['teacher']).abs().sum(-1)/2
        exact = (p[:, :, m['reference_indices']]-m['reference']).abs().sum(-1)/2
        effect = effect_table(critic, m['cached'])
        rows.append(dict(world=index, products=m['world']['money'].shape[1], mean_tv=float(tv.mean()),
            exact_reference_mean_tv=float(exact.mean()), p95_state_tv=float(tv.quantile(.95)),
            learned_effect_sigma_abs_p95=float(effect.abs().quantile(.95)),
            learned_effect_sigma_abs_max=float(effect.abs().max())))
    return dict(passed=all(r['exact_reference_mean_tv'] < .03 for r in rows),
                mean_tv=float(np.mean([r['mean_tv'] for r in rows])),
                worst_world_tv=max(r['exact_reference_mean_tv'] for r in rows), records=rows)


def update(critic, workspaces, optimizer):
    optimizer.zero_grad(); objective = 0.
    # 32 balanced draws = four copies of each fixed world. Coalescing duplicate
    # draws gives exactly the same average gradient, with 1/8 weight per world.
    for m in workspaces:
        _, logs = policy(critic, m)
        clean = torch.where(torch.isfinite(logs), logs, torch.zeros_like(logs))
        loss = (-(m['teacher']*clean).sum(-1).mean()-m['entropy'])/len(workspaces)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite policy KL; experiment stopped.')
        loss.backward(); objective += float(loss.detach())
    if not all(torch.isfinite(p.grad).all() for p in critic.parameters() if p.grad is not None):
        raise RuntimeError('Nonfinite shared-critic gradients.')
    gradient = float(torch.nn.utils.clip_grad_norm_(critic.parameters(), 10))
    optimizer.step()
    return objective, gradient


def run(args):
    torch.set_num_threads(1); torch.manual_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = dict(status='RUNNING', stage=args.stage, device='CPU', shared_networks=1,
        fixed_worlds=8, balanced_world_draws_per_step=32, unique_worlds_per_step=8,
        policy_only=True, value_pretraining_steps=0, learned_horizon_multipliers=False,
        effect_units='sigma', inference_joint_dp_updates=0, real_purchase_rows_used=0,
        started_utc=datetime.now(timezone.utc).isoformat(), code_sha256=fingerprint())
    destination = OUT/('cpu_dry_run.json' if args.stage == 'dry' else 'eight_world_fit.json')
    runtime.dump(destination, manifest)
    started = time.perf_counter()
    try:
        if args.stage == 'fit':
            dry = json.loads((OUT/'cpu_dry_run.json').read_text())
            if dry['status'] != 'CPU_DRY_PASS' or dry['code_sha256'] != fingerprint():
                raise RuntimeError('Run the current intended CPU dry path before the fit.')
        workspaces = make_workspaces(); preparation = time.perf_counter()-started
        critic = SigmaCritic(96)
        optimizer = torch.optim.Adam(critic.parameters(), lr=args.lr)
        initial = assess(critic, workspaces); history = []; best = initial['worst_world_tv']
        steps = 3 if args.stage == 'dry' else args.steps
        training_start = time.perf_counter()
        for step in range(1, steps+1):
            loss, gradient = update(critic, workspaces, optimizer)
            if step == 1 or step % 100 == 0 or step == steps:
                score = assess(critic, workspaces)
                row = dict(step=step, policy_kl=loss, gradient_norm_before_clip=gradient,
                    seconds=time.perf_counter()-training_start, **score)
                history.append(row)
                print(json.dumps({k: v for k, v in row.items() if k != 'records'}), flush=True)
                runtime.dump(OUT/('dry_history.json' if args.stage == 'dry' else 'fit_history.json'), history)
                if score['worst_world_tv'] < best:
                    best = score['worst_world_tv']
                    torch.save(dict(state_dict=critic.state_dict(), width=96, version=critic.version,
                        step=step, score=score, seed=SEED), OUT/('dry_checkpoint.pt' if args.stage == 'dry' else 'best_critic.pt'))
                if args.stage == 'fit' and score['passed']:
                    break
        manifest.update(status='CPU_DRY_PASS' if args.stage == 'dry' else 'EIGHT_WORLD_FIT_PASS' if score['passed'] else 'EIGHT_WORLD_FIT_FAILED',
            initial=initial, final=score, steps=step, learning_rate=args.lr, preparation_seconds=preparation,
            training_seconds=time.perf_counter()-training_start, seconds=time.perf_counter()-started,
            peak_cpu_working_set_mb=peak_memory_mb(), scaled_to_512=False, gpu_training_steps=0)
        if args.stage == 'fit' and not score['passed']:
            raise RuntimeError('The shared critic did not fit every fixed world below 0.03; no 512-world run started.')
    except BaseException as error:
        if manifest['status'] == 'RUNNING':
            manifest['status'] = 'FAILED'
        manifest.update(error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        runtime.dump(destination, manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('dry', 'fit'), default='dry')
    parser.add_argument('--steps', type=int, default=3000)
    parser.add_argument('--lr', type=float, default=.001)
    run(parser.parse_args())

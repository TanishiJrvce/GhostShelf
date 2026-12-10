"""Isolated 100-update projection-distillation pilot, warm original400.

The locked owner rule is applied after the fixed pilot budget, with canary
and tied/untied training/held-out errors in every outcome. No old run resumes.
"""
import argparse
import hashlib
import itertools
import json
import os
import time

import numpy as np
import torch

import phase4_runtime as rt
import train_phase4_extended_runout as base
from preflight_phase4_distillation import actor as warm_actor, sources as preflight_sources, update
from phase4_distillation_readiness import check
from phase4_distillation_data import Targets, prepare_history, prepare_pool, supervised_batch
from phase4_distillation_evaluation import HELDOUT, report as potential_report
from phase4_evaluation_journal import digest
from phase4_history_data import primitive_cache
from phase4_io import save_torch
from phase4_observed_history import query_logs, score_observations
from phase4_posterior_policy import policy_loss_logged
from phase4_posterior_supervision import posterior_kl
from phase4_runout_monotone import monotone_loss
from phase4_runout_supervision import inference_metrics, posterior
from train_phase4_posterior_kl import draw_history
from phase4_posterior_supervision import history_posterior_loss

OUT = rt.OUT / 'projection_distillation'
PILOT_UPDATES = 100


def sources():
    names = ('train_phase4_distillation.py', 'phase4_distillation_evaluation.py',
             'phase4_distillation_readiness.py', 'phase4_posterior_policy.py',
             'phase4_posterior_supervision.py', 'phase4_runout_monotone.py')
    return dict(preflight_sources(), **{n: hashlib.sha256((rt.ROOT / 'scripts' / n).read_bytes()).hexdigest() for n in names})


def configuration():
    weight = json.loads((OUT / 'loss_weight.json').read_text())['global_supervised_weight']
    rule = hashlib.sha256((OUT / 'evaluation_decision_rule.json').read_bytes()).hexdigest()
    return dict(pilot_updates=PILOT_UPDATES, warm_start='original step400 actor weights',
                optimizer_note='optimizer reset at warm start', Adam_lr=1e-4, clip_gradient_norm=10.,
                global_supervised_weight=weight, tie_dependent_weighting=False,
                policy_worlds_per_step=32, matched_pair_worlds=8, occupancy_weights=[.7, .3],
                history_weeks=156, histories_per_world_per_update=1,
                history_schedule='Four two-product updates, then four three-product updates, repeating',
                history_worlds_per_update={'2': 1, '3': 2}, history_aggregate_weight={'2': 1., '3': 2.},
                monotone_penalty_every=25, policy_pool_refresh_updates=100,
                policy_start_block=4, seed=20261213, decision_rule_sha256=rule,
                checkpoint_every_completed_update=True, final_worlds_used=False,
                designated_result_update=100, intermediate_heldout_evaluations=False,
                two_product_baseline_mean_world_K_RMS=.505242997664712,
                two_product_failure_threshold=.56,
                extension='Only after the update100 result is in (0.25,0.50]; resume optimizer and RNG; announce budget/time first')


def prerequisites():
    check()
    for backend in ('cpu', 'gpu'):
        r = json.loads((OUT / f'{backend}_preflight.json').read_text())
        if r['status'] != 'PASS' or r['source'] != preflight_sources():
            raise RuntimeError(f'Current {backend} preflight required')
    if json.loads((OUT / 'evaluation_only/build.json').read_text())['status'] != 'COMPLETE':
        raise RuntimeError('Fixed tied/untied reporting sample is incomplete')


def save(actor, optimizer, rng, step, config):
    state = primitive_cache(dict(state_dict=actor.state_dict(), optimizer=optimizer.state_dict(),
                rng_state=rng.bit_generator.state, torch_rng_state=torch.get_rng_state(),
                cuda_rng_states=torch.cuda.get_rng_state_all() if next(actor.parameters()).is_cuda else [],
                step=step, width=actor.width, version=actor.version, source=sources(), configuration=config))
    save_torch(OUT / 'latest.pt', state)
    save_torch(OUT / f'checkpoints/step_{step:06d}.pt', state)
    return state


@torch.no_grad()
def recovery(actor, seed, histories, role, step, device, products=3):
    """Durable complete world result and curves, keyed by weights/data/source."""
    identity = dict(actor_sha256=digest(actor), source=sources(), data_source=base.data_hashes(),
                    seed=seed, histories=histories, role=role, step=step, products=products)
    folder = OUT / 'recovery' / f'step_{step:06d}'
    path = folder / f'{seed}.pt'
    if path.exists():
        data = torch.load(path, weights_only=True, map_location='cpu')
        if data['identity'] != identity:
            raise RuntimeError('Recovery cache identity mismatch')
        return data['row']
    group = prepare_history(base.cohort(seed, products, histories, 'cpu', role))
    exact, neural = [], []
    for record in group['records']:
        logs = query_logs(actor, record['world'], record['plan'], device, 32)
        neural.append(score_observations(logs, record['plan'], prefixes=(156,))[0].cpu())
        exact.append(record['exact'][156][0])
    e, n = torch.stack(exact, -1), torch.stack(neural, -1)
    kl, per_history = posterior_kl(e, n)
    candidates = list(itertools.product(*group['coordinates']))
    ep = posterior(e.numpy(), candidates, np.asarray(group['truth']))
    np_ = posterior(n.numpy(), candidates, np.asarray(group['truth']))
    row = dict(inference_metrics(e, n, group), posterior_kl=float(kl),
               per_history_posterior_kl=per_history.tolist(),
               per_history_exact_K=ep['mean'][:, 1].tolist(),
               per_history_neural_K=np_['mean'][:, 1].tolist(),
               per_history_K_displacement=(np_['mean'][:, 1] - ep['mean'][:, 1]).tolist())
    save_torch(path, dict(identity=identity, row=row, exact_joint=e, neural_joint=n,
                         coordinates=group['coordinates']))
    rt.dump(path.with_suffix('.json'), row)
    return row


def evaluation(actor, step, device):
    rows = []
    for seed in HELDOUT:
        rows.append(recovery(actor, seed, 4, 'training_history', step, device))
        rt.dump(OUT / 'evaluation_progress.json', dict(step=step, completed_worlds=len(rows), worlds=13))
    canary = recovery(actor, 1740946, 8, 'selection', step, device)
    two_product = [recovery(actor, base.SELECTION_SEED + 200 + index, 8, 'selection', step, device, products=2)
                   for index in (0, 1, 2, 15)]
    # Match the historical probe's MEAN OF WORLD RMS, not pooled RMS.
    two_d = float(np.mean([r['rms_displacement'][1] for r in two_product]))
    two_baseline = .505242997664712
    displacement = np.concatenate([r['per_history_K_displacement'] for r in rows])
    d = float(np.sqrt(np.mean(displacement ** 2)))
    if d <= .25:
        classification, select = 'consistent with the 10% gate', True
    elif d <= .50:
        classification, select = 'partial improvement; not expected to pass', True
    else:
        classification, select = 'no meaningful gain', False
    canary_failure = any(k == 0. for k in canary['per_history_neural_K'])
    path = OUT / f'potential_errors_step_{step:06d}.json'
    errors = potential_report(actor, device, digest(actor), path)
    result = dict(step=step, K_RMS_displacement=d, baseline_network400=.7028752543988067,
                  classification=classification, run_selection=select,
                  mean_signed_K_displacement=float(displacement.mean()), worlds=rows,
                  designated_result=(step == 100), checkpoint_choice='Final update100, fixed before evaluation; no intermediate held-out checkpoint selection',
                  two_product_no_regression=dict(mean_world_K_RMS_displacement=two_d,
                      step400_baseline=two_baseline, fractional_change=two_d/two_baseline-1.,
                      owner_failure_threshold=.56, exact_10percent_reference=two_baseline*1.1,
                      failed=two_d>.56, worlds=two_product),
                  canary=canary, canary_any_estimate_exactly_zero_failure=canary_failure,
                  potential_errors=errors, potential_errors_file=str(path),
                  decision_rule=json.loads((OUT / 'evaluation_decision_rule.json').read_text()),
                  historical_scope='Eight worlds excluded from distillation; historically seen by warm-start model')
    result_path = OUT / ('pilot_evaluation.json' if step == 100 else f'extension_evaluation_update_{step:06d}.json')
    rt.dump(result_path, result)
    rt.dump(OUT / f'evaluation_update_{step:06d}.json', result)
    if select:
        # Attach conditioning to complete selection groups without changing
        # their menus, histories, prior, parameter grid or inference settings.
        original = base.cohort
        def conditioned_cohort(*args, **kwargs):
            return prepare_history(original(*args, **kwargs))
        base.cohort = conditioned_cohort
        from phase4_evaluation_journal import wrap
        base.history_loss = wrap(base.history_loss, lambda: OUT, base.data_hashes)
        try:
            args = argparse.Namespace(selection_worlds=32, selection_histories=8, device=device, chunk=32)
            result['selection'] = base.selection(actor, args, step)
        finally:
            base.cohort = original
        rt.dump(result_path, result)
        rt.dump(OUT / f'evaluation_update_{step:06d}.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('cpu', 'train'), required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--target-updates', type=int, default=PILOT_UPDATES)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    base.OUT = OUT
    prerequisites()
    config = configuration()
    if args.target_updates < PILOT_UPDATES or (args.target_updates > PILOT_UPDATES and not args.resume):
        raise ValueError('The first pilot is exactly100 updates; extensions must resume it')
    if args.target_updates > PILOT_UPDATES:
        measured = json.loads((OUT / 'pilot_evaluation.json').read_text())
        if not .25 < measured['K_RMS_displacement'] <= .50:
            raise RuntimeError('Owner extension rule requires update100 in the (0.25,0.50] band')
    device = 'cpu' if args.stage == 'cpu' else 'cuda'
    actor = warm_actor(device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=config['Adam_lr'])
    rng = np.random.default_rng(config['seed'])
    step = 0
    if args.resume:
        if args.stage != 'train':
            raise ValueError('Resume is only for this pilot training')
        state = torch.load(OUT / 'latest.pt', weights_only=True, map_location='cpu')
        if state['source'] != sources() or state['configuration'] != config:
            raise RuntimeError('Pilot resume source/configuration mismatch')
        actor.load_state_dict(state['state_dict'])
        optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state = state['rng_state']
        torch.set_rng_state(state['torch_rng_state'])
        torch.cuda.set_rng_state_all(state['cuda_rng_states'])
        step = state['step']
    elif args.stage == 'train' and (OUT / 'latest.pt').exists():
        raise RuntimeError('Pilot checkpoint exists; use --resume')
    manifest = dict(status='RUNNING', stage=args.stage, step=step, target_updates=args.target_updates, configuration=config, source=sources(),
                    old_runs_resumed=False, optimizer_reset_at_warm_start=True,
                    optimizer_state_entries_at_start=len(optimizer.state))
    rt.dump(OUT / f'pilot_{args.stage}_manifest.json', manifest)
    targets = Targets()
    try:
        if args.stage == 'cpu':
            pool = prepare_pool(base.pool(3, 32, 'cpu'))
            ids = targets.draw(np.random.default_rng(7405))
            detail = update(actor, pool, targets, ids, 'cpu', 3, config['global_supervised_weight'])
            norm = float(torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.))
            before = digest(actor)
            optimizer.step()
            if not optimizer.state or before == digest(actor):
                raise RuntimeError('Fresh Adam did not perform the CPU update')
            if not all(bool(torch.isfinite(p).all()) for p in actor.parameters()):
                raise RuntimeError('Nonfinite parameters after CPU Adam update')
            # Exercise the exact checkpoint payload without touching latest.pt.
            state = primitive_cache(dict(state_dict=actor.state_dict(), optimizer=optimizer.state_dict(),
                                         rng_state=rng.bit_generator.state, torch_rng_state=torch.get_rng_state()))
            path = OUT / 'pilot_cpu_checkpoint.pt'
            save_torch(path, state)
            restored = torch.load(path, weights_only=True, map_location='cpu')
            if restored['rng_state'] != state['rng_state'] or any(not torch.equal(v, restored['state_dict'][k]) for k, v in state['state_dict'].items()):
                raise RuntimeError('CPU checkpoint roundtrip failed')
            rt.dump(OUT / 'pilot_cpu.json', dict(status='PASS', source=sources(), detail=detail,
                     gradient_norm_before_clip=norm, fresh_Adam_update=True, optimizer_state_saved=True,
                     checkpoint_roundtrip_passed=True, tied_and_untied_weights_identical=True))
        else:
            cpu = json.loads((OUT / 'pilot_cpu.json').read_text())
            if cpu['status'] != 'PASS' or cpu['source'] != sources():
                raise RuntimeError('Matching pilot CPU Adam/checkpoint test required')
            save(actor, optimizer, rng, step, config)
            data, block = None, None
            for current in range(step + 1, args.target_updates + 1):
                tick = time.perf_counter()
                new_block = 4 + (current - 1) // 100
                if new_block != block:
                    data = prepare_pool(base.pool(new_block, 32, device))
                    block = new_block
                optimizer.zero_grad()
                policy = policy_loss_logged(actor, data, rng, device, chunk=32)
                supervised = supervised_batch(actor, targets, targets.draw(rng), device,
                                               weight=config['global_supervised_weight'])
                j = 2 if (current - 1) % 8 < 4 else 3
                details = []
                groups = draw_history(rng, j, True, 1)
                for group in groups:
                    prepare_history(group)
                    _, detail = history_posterior_loss(actor, group, device, True, 32,
                                     weight=(1. if j == 2 else 2.) / len(groups))
                    details.append(detail)
                response = monotone_loss(actor, data, rng, device, 32) if current % 25 == 0 else None
                if not all(bool(torch.isfinite(p.grad).all()) for p in actor.parameters() if p.grad is not None):
                    raise RuntimeError('Nonfinite pilot gradient')
                norm = float(torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.))
                optimizer.step()
                torch.cuda.synchronize()
                save(actor, optimizer, rng, current, config)
                progress = dict(status='RUNNING', step=current, policy=policy, supervised=supervised,
                                history_products=j, history_seeds=[g['seed'] for g in groups],
                                history=details, response=response, gradient_norm_before_clip=norm,
                                update_seconds=time.perf_counter() - tick)
                with (OUT / 'pilot_losses.jsonl').open('a') as f:
                    f.write(json.dumps(progress, allow_nan=False) + '\n')
                    f.flush()
                    os.fsync(f.fileno())
                rt.dump(OUT / 'pilot_progress.json', progress)
                manifest['step'] = current
                rt.dump(OUT / 'pilot_train_manifest.json', manifest)
            result = evaluation(actor, args.target_updates, device)
            manifest['decision'] = result['classification']
        manifest['status'] = 'COMPLETE'
    except BaseException as error:
        manifest.update(status='FAILED', error=str(error))
        raise
    finally:
        rt.dump(OUT / f'pilot_{args.stage}_manifest.json', manifest)


if __name__ == '__main__':
    main()

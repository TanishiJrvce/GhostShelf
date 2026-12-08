"""Broader policy-only training on the proven sigma-unit shared-critic path."""
import argparse
import hashlib
import json
import time
import traceback
from datetime import datetime, timezone
import phase4_runtime as runtime
import numpy as np
import torch
from phase4_sigma_critic import SigmaCritic
from phase4_sigma_batch import WorkspaceCache, effect_tables, policy_update, assess, policy_from_effect
from phase4_train_joint_value import build_dataset
from run_phase4_sigma_test import peak_memory_mb

OUT = runtime.OUT/'sigma_global'


def hashes():
    files = ('phase4_train_sigma.py', 'phase4_sigma_batch.py', 'phase4_sigma_critic.py',
        'phase4_value_worlds.py', 'phase4_joint_value.py', 'phase4_joint.py',
        'phase4_basket.py', 'phase4_worlds.py', 'phase4_single.py', 'phase4_scenarios.py')
    return {name: hashlib.sha256((runtime.ROOT/'scripts'/name).read_bytes()).hexdigest() for name in files}


def require_fixed_fit():
    fit = json.loads((runtime.OUT/'sigma_policy_test/eight_world_fit.json').read_text())
    checked = json.loads((runtime.OUT/'sigma_policy_test/checkpoint_verification.json').read_text())
    if fit['status'] != 'EIGHT_WORLD_FIT_PASS' or checked['status'] != 'PASS':
        raise RuntimeError('The shared eight-world prerequisite has not passed.')
    if checked['code_sha256']['phase4_sigma_critic.py'] != hashes()['phase4_sigma_critic.py']:
        raise RuntimeError('Reverify the eight-world checkpoint after changing the critic.')


def datasets(settings):
    if settings % 2 or not 32 <= settings <= 1024:
        raise ValueError('Use an even total with at least 16 worlds of each size; the saved simulation cache holds 1024.')
    training = {}; validation = {}
    for j in (2, 3):
        stored = build_dataset('critic_train_'+str(j), 512, j, 107314+j, device='cpu')
        training[j] = dict(worlds=stored['worlds'][:settings//2], targets=stored['targets'][:settings//2])
        validation[j] = build_dataset('critic_validation_'+str(j), 32, j, 207314+j, device='cpu')
    return training, validation


def initial_critic(device):
    saved = torch.load(runtime.OUT/'sigma_policy_test/best_critic.pt', weights_only=True, map_location=device)
    model = SigmaCritic(saved['width']).to(device); model.load_state_dict(saved['state_dict'])
    return model


def sample(cache, rng):
    # Actual distinct worlds: 16 two-product plus 16 three-product settings.
    return [cache.get(j, int(i)) for j in (2, 3)
            for i in rng.choice(len(cache.collections[j]['worlds']), 16, replace=False)]


def cpu_dry(training):
    require_fixed_fit(); torch.manual_seed(73140)
    cache = WorkspaceCache(training, 'cpu', 1024**3)
    model = initial_critic('cpu'); optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    batch = sample(cache, np.random.default_rng(73140)); start = time.perf_counter()
    # Check that batching changes neither stock values nor their gradients.
    from phase4_sigma_critic import effect_table
    maximum = 0.
    with torch.no_grad():
        for j in (2, 3):
            group = [m for m in batch if m['products'] == j]
            values = effect_tables(model, group)
            maximum = max(maximum, max(float((v-effect_table(model, m['cached'])).abs().max())
                                      for m, v in zip(group, values)))
    if maximum > 2e-4: raise RuntimeError('Batched sigma-unit evaluation differs from the proven evaluator.')
    losses = [policy_update(model, batch, optimizer)[0] for _ in range(3)]
    report = dict(status='CPU_DRY_PASS', worlds_per_update=32, unique_worlds_per_update=32,
        updates=3, losses=losses, max_effect_batch_difference=maximum,
        seconds=time.perf_counter()-start, peak_working_set_mb=peak_memory_mb(), code_sha256=hashes())
    runtime.dump(OUT/'cpu_dry_run.json', report); print(json.dumps(report), flush=True)
    return report


def gpu_probe(training):
    dry = json.loads((OUT/'cpu_dry_run.json').read_text())
    if dry['status'] != 'CPU_DRY_PASS' or dry['code_sha256'] != hashes():
        raise RuntimeError('Run the current actual 32-world CPU path before GPU work.')
    if not torch.cuda.is_available(): raise RuntimeError('The authorized GPU is not available.')
    torch.cuda.reset_peak_memory_stats()
    total = torch.cuda.get_device_properties(0).total_memory
    cache = WorkspaceCache(training, 'cuda', int(total*.25))
    model = initial_critic('cuda'); optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    batch = sample(cache, np.random.default_rng(73140)); start = time.perf_counter()
    losses = [policy_update(model, batch, optimizer)[0] for _ in range(5)]
    torch.cuda.synchronize()
    report = dict(status='GPU_PROBE_PASS', worlds_per_update=32, updates=5, losses=losses,
        seconds=time.perf_counter()-start, peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2,
        peak_reserved_mb=torch.cuda.max_memory_reserved()/1024**2, cache_budget_mb=cache.budget/1024**2,
        device=torch.cuda.get_device_name(), code_sha256=hashes())
    runtime.dump(OUT/'gpu_probe.json', report); print(json.dumps(report), flush=True)
    if report['peak_reserved_mb'] > total/1024**2*.85:
        raise RuntimeError('The measured workload needs memory optimization before scaling.')
    return report


def train(training, validation, args):
    probe = json.loads((OUT/'gpu_probe.json').read_text())
    if probe['status'] != 'GPU_PROBE_PASS' or probe['code_sha256'] != hashes():
        raise RuntimeError('Run the current measured GPU probe before broader training.')
    torch.manual_seed(73140); rng = np.random.default_rng(73140)
    total = torch.cuda.get_device_properties(0).total_memory
    cache = WorkspaceCache(training, 'cuda', int(total*.25))
    valid = WorkspaceCache(validation, 'cuda', int(total*.08))
    model = initial_critic('cuda'); optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    first = 0; best = float('inf'); history = []; previous_seconds = 0.
    if args.resume:
        saved = torch.load(OUT/'critic_training.pt', weights_only=True, map_location='cuda')
        if saved['code_sha256'] != hashes(): raise RuntimeError('Resume source changed; preserve the prior run and reverify before continuing.')
        model.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer']); first = saved['step']
        rng.bit_generator.state = saved['rng_state']
        history = json.loads((OUT/'training_history.json').read_text()); previous_seconds = history[-1]['seconds']
        best = min(row['selection_score'] for row in history)
    started = time.perf_counter()
    for step in range(first+1, args.steps+1):
        batch = sample(cache, rng); loss, gradient = policy_update(model, batch, optimizer)
        for group in optimizer.param_groups: group['lr'] = args.lr*(.2+.8*(1-step/args.steps))
        if step == first+1 or step % 250 == 0 or step == args.steps:
            score = assess(model, valid, 32); fit = assess(model, cache, 8)
            selection = sum(r['mean_tv']+r['percentile95_tv'] for r in score['by_products'].values())
            row = dict(step=step, policy_kl=loss, gradient_norm=gradient, validation=score, training_fit=fit,
                selection_score=selection, seconds=previous_seconds+time.perf_counter()-started,
                cache_mb=cache.bytes/1024**2, peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2)
            history.append(row); runtime.dump(OUT/'training_history.json', history)
            print(json.dumps({k: v for k, v in row.items() if k not in ('validation', 'training_fit')} |
                             dict(validation=score['by_products'], training_fit=fit['by_products'])), flush=True)
            saved = dict(state_dict=model.state_dict(), optimizer=optimizer.state_dict(), width=model.width,
                version=model.version, step=step, total_training_worlds=args.settings, validation=score,
                code_sha256=hashes(), rng_state=rng.bit_generator.state)
            torch.save(saved, OUT/'critic_training.pt')
            if selection < best:
                best = selection; torch.save(saved, OUT/'critic_best.pt')
            if score['passed'] and fit['passed']: break
    saved = torch.load(OUT/'critic_best.pt', weights_only=True, map_location='cuda')
    model.load_state_dict(saved['state_dict']); score = assess(model, valid, 32)
    report = dict(status='PASS' if score['passed'] else 'NEEDS_FURTHER_TRAINING', step=saved['step'],
        total_training_worlds=args.settings, distinct_worlds_per_step=32, policy_only=True,
        value_pretraining_steps=0, effect_units='sigma', **score)
    runtime.dump(OUT/'critic_validation.json', report)
    if not score['passed']: raise RuntimeError('Broader policy accuracy needs further training or correction; checkpoint saved.')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=('dry', 'probe', 'train'), default='dry')
    parser.add_argument('--settings', type=int, default=512); parser.add_argument('--steps', type=int, default=12000)
    parser.add_argument('--lr', type=float, default=.001); parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(); torch.set_num_threads(1); OUT.mkdir(parents=True, exist_ok=True)
    manifest = dict(status='RUNNING', stage=args.stage, started_utc=datetime.now(timezone.utc).isoformat(),
                    code_sha256=hashes(), real_purchase_rows_used=0)
    runtime.dump(OUT/(args.stage+'_manifest.json'), manifest)
    try:
        require_fixed_fit(); training, validation = datasets(args.settings)
        if args.stage == 'dry': cpu_dry(training)
        elif args.stage == 'probe': gpu_probe(training)
        else: train(training, validation, args)
        manifest['status'] = 'PASS'
    except BaseException as error:
        manifest.update(status='FAILED', error=str(error), traceback=traceback.format_exc()); raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        runtime.dump(OUT/(args.stage+'_manifest.json'), manifest)


if __name__ == '__main__': main()

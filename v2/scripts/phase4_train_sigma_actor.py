"""Scalable whole-trip actor trained by batched simulator policy improvement."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import phase4_runtime as runtime
import numpy as np
import torch
from phase4_io import save_torch
from phase4_sigma_critic import SigmaCritic
from phase4_sigma_actor import SigmaTripPolicy
from phase4_sigma_batch import WorkspaceCache
from phase4_sigma_replay import record, collate, predict, update
from phase4_train_sigma import datasets
from run_phase4_sigma_test import peak_memory_mb

OUT = runtime.OUT/'sigma_actor_global'; DATA = runtime.DATA/'sigma_actor_replay'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    return {name: sha(runtime.ROOT/'scripts'/name) for name in
        ('phase4_train_sigma_actor.py', 'phase4_sigma_actor.py', 'phase4_sigma_replay.py',
         'phase4_sigma_critic.py', 'phase4_io.py')}


def feature_critic(device):
    path = OUT/'feature_critic.pt'
    if not path.exists():
        saved = torch.load(runtime.OUT/'sigma_global/critic_best.pt', weights_only=True, map_location='cpu')
        save_torch(path, {key: saved[key] for key in ('state_dict', 'width', 'version', 'step', 'code_sha256')})
    saved = torch.load(path, weights_only=True, map_location=device)
    critic = SigmaCritic(saved['width']).to(device); critic.load_state_dict(saved['state_dict']); critic.eval()
    for p in critic.parameters(): p.requires_grad_(False)
    return critic


def initial_actor(device):
    saved = torch.load(runtime.OUT/'sigma_actor_test/fit_best.pt', weights_only=True, map_location=device)
    actor = SigmaTripPolicy(saved['width']).to(device); actor.load_state_dict(saved['state_dict'])
    return actor


def collection(stored, critic, name, device, limit=None):
    source = {key: sha(runtime.ROOT/'scripts'/key) for key in
              ('phase4_sigma_actor.py', 'phase4_sigma_replay.py', 'phase4_sigma_critic.py',
               'phase4_basket.py', 'phase4_joint.py', 'phase4_joint_value.py', 'phase4_value_actor.py')}
    count = len(stored['worlds']) if limit is None else min(limit, len(stored['worlds']))
    data_digest = hashlib.sha256()
    for world, target in zip(stored['worlds'][:count], stored['targets'][:count]):
        for key, tensor in sorted(world.items()):
            data_digest.update((key+str(tensor.dtype)+str(tuple(tensor.shape))).encode())
            data_digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        data_digest.update(target.detach().cpu().contiguous().numpy().tobytes())
    fingerprint = dict(source=source, feature_critic_sha256=sha(OUT/'feature_critic.pt'),
                       records=count, source_worlds_and_targets_sha256=data_digest.hexdigest())
    folder = DATA/name; folder.mkdir(parents=True, exist_ok=True); meta = folder/'manifest.json'
    if meta.exists() and json.loads(meta.read_text()).get('fingerprint') == fingerprint:
        return [torch.load(folder/(str(i)+'.pt'), weights_only=True, map_location='cpu') for i in range(fingerprint['records'])]
    j = stored['worlds'][0]['money'].shape[1]
    cache = WorkspaceCache({j: stored}, device, 256*1024**2)
    result = []; started = time.perf_counter(); maximum_cast_tv = 0.
    for i in range(fingerprint['records']):
        m = cache.get(j, i); r = record(critic, m)
        cast = r['teacher'].double().to(device).reshape_as(m['teacher'])
        maximum_cast_tv = max(maximum_cast_tv, float((cast-m['teacher']).abs().sum(-1).max()/2))
        save_torch(folder/(str(i)+'.pt'), r); result.append(r)
        if (i+1) % 32 == 0:
            print(f'Actor replay {name}: {i+1}/{fingerprint["records"]}, {time.perf_counter()-started:.1f}s', flush=True)
    if maximum_cast_tv > 1e-5: raise RuntimeError('Replay probability precision exceeds its numerical budget.')
    runtime.dump(meta, dict(status='COMPLETE', fingerprint=fingerprint, seconds=time.perf_counter()-started,
        maximum_probability_cast_tv=maximum_cast_tv, training_targets='Own known-model maximum-entropy planner; independent reference labels unused.'))
    return result


def batches(collections, device, rng):
    result = []
    for j in (2, 3):
        selected = rng.choice(len(collections[j]), 16, replace=False)
        records = [collections[j][int(i)] for i in selected]
        rows = [torch.as_tensor(rng.integers(len(r['stocks']), size=64)) for r in records]
        result.append(collate(records, rows, device))
    return result


@torch.no_grad()
def assess(actor, collections, device, limit=32):
    groups = {}; records = []
    for j, collection in collections.items():
        scores = []
        for index, r in enumerate(collection[:limit]):
            error = 0.; count = 0
            for rows in torch.arange(len(r['stocks'])).split(128):
                batch = collate([r], [rows], device); p, _ = predict(actor, batch)
                error += float((p-batch['target']).abs().sum(-1).sum()/2); count += len(rows)
            score = error/count; scores.append(score); records.append(dict(products=j, setting=index, mean_tv=score))
        groups[str(j)] = dict(settings=len(scores), mean_tv=float(np.mean(scores)),
                             percentile95_tv=float(np.quantile(scores, .95)), worst_tv=max(scores))
    return dict(passed=all(r['mean_tv'] <= .03 and r['percentile95_tv'] <= .10 for r in groups.values()),
                by_products=groups, records=records)


def dry(training):
    small = {j: dict(worlds=v['worlds'][:16], targets=v['targets'][:16]) for j, v in training.items()}
    critic = feature_critic('cpu')
    records = {j: collection(v, critic, 'cpu_dry_'+str(j), 'cpu') for j, v in small.items()}
    actor = initial_actor('cpu'); optimizer = torch.optim.Adam(actor.parameters(), lr=.001)
    start = time.perf_counter(); rng = np.random.default_rng(83140)
    losses = [update(actor, batches(records, 'cpu', rng), optimizer)[0] for _ in range(3)]
    report = dict(status='PASS', losses=losses, unique_worlds_per_step=32, states_per_world=64,
        seconds=time.perf_counter()-start, peak_working_set_mb=peak_memory_mb(), code_sha256=code_hashes(),
        feature_critic_sha256=sha(OUT/'feature_critic.pt'))
    runtime.dump(OUT/'cpu_dry_run.json', report); print(json.dumps(report), flush=True)


def probe():
    dry_report = json.loads((OUT/'cpu_dry_run.json').read_text())
    if dry_report['status'] != 'PASS' or dry_report['code_sha256'] != code_hashes(): raise RuntimeError('Run the current actor CPU batch path first.')
    records = {j: [torch.load(DATA/('cpu_dry_'+str(j))/(str(i)+'.pt'), weights_only=True, map_location='cpu')
                   for i in range(16)] for j in (2, 3)}
    actor = initial_actor('cuda'); optimizer = torch.optim.Adam(actor.parameters(), lr=.001)
    torch.cuda.reset_peak_memory_stats(); start = time.perf_counter(); rng = np.random.default_rng(83140)
    losses = [update(actor, batches(records, 'cuda', rng), optimizer)[0] for _ in range(5)]
    torch.cuda.synchronize(); free, total = torch.cuda.mem_get_info()
    report = dict(status='PASS', losses=losses, seconds=time.perf_counter()-start,
        peak_allocated_mb=torch.cuda.max_memory_allocated()/1024**2, free_device_mb=free/1024**2,
        code_sha256=code_hashes(), feature_critic_sha256=sha(OUT/'feature_critic.pt'))
    runtime.dump(OUT/'gpu_probe.json', report); print(json.dumps(report), flush=True)


def train(training, validation, args, run_hashes):
    checked = json.loads((OUT/'gpu_probe.json').read_text())
    if checked['status'] != 'PASS' or checked['code_sha256'] != run_hashes: raise RuntimeError('Run the current measured actor probe before scaling.')
    critic = feature_critic('cuda')
    train_records = {j: collection(v, critic, 'training_'+str(j), 'cuda') for j, v in training.items()}
    valid_records = {j: collection(v, critic, 'validation_'+str(j), 'cuda') for j, v in validation.items()}
    del critic; torch.cuda.empty_cache()
    actor = initial_actor('cuda'); optimizer = torch.optim.Adam(actor.parameters(), lr=.001)
    first = 0; best = float('inf'); history = []; previous_seconds = 0.; rng = np.random.default_rng(83140)
    if args.resume:
        saved = torch.load(OUT/'actor_training.pt', weights_only=True, map_location='cuda')
        if saved['code_sha256'] != run_hashes or saved['feature_critic_sha256'] != sha(OUT/'feature_critic.pt'):
            raise RuntimeError('Actor resume source/feature critic changed; preserve this run before making a new one.')
        actor.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer']); first = saved['step']
        rng.bit_generator.state = saved['rng_state']; history = json.loads((OUT/'training_history.json').read_text())
        best = min(r['selection_score'] for r in history); previous_seconds = history[-1]['seconds']
    start = time.perf_counter()
    for step in range(first+1, args.steps+1):
        loss, norm = update(actor, batches(train_records, 'cuda', rng), optimizer)
        for group in optimizer.param_groups: group['lr'] = .001*(.2+.8*(1-step/args.steps))
        if step == first+1 or step % 500 == 0 or step == args.steps:
            score = assess(actor, valid_records, 'cuda', 32); fit = assess(actor, train_records, 'cuda', 8)
            selection = sum(r['mean_tv']+r['percentile95_tv'] for r in score['by_products'].values())
            row = dict(step=step, policy_kl=loss, gradient_norm=norm, validation=score, training_fit=fit,
                selection_score=selection, seconds=previous_seconds+time.perf_counter()-start)
            history.append(row); runtime.dump(OUT/'training_history.json', history)
            print(json.dumps({k: v for k, v in row.items() if k not in ('validation', 'training_fit')} |
                             dict(validation=score['by_products'], training_fit=fit['by_products'])), flush=True)
            saved = dict(state_dict=actor.state_dict(), optimizer=optimizer.state_dict(), width=64,
                version=actor.version, step=step, feature_critic_sha256=sha(OUT/'feature_critic.pt'),
                code_sha256=run_hashes, rng_state=rng.bit_generator.state, total_training_worlds=args.settings)
            save_torch(OUT/'actor_training.pt', saved)
            if selection < best: best = selection; save_torch(OUT/'actor_best.pt', saved)
            if score['passed'] and fit['passed']: break
    best_saved = torch.load(OUT/'actor_best.pt', weights_only=True, map_location='cuda')
    actor.load_state_dict(best_saved['state_dict']); score = assess(actor, valid_records, 'cuda', 32)
    runtime.dump(OUT/'actor_validation.json', dict(status='PASS' if score['passed'] else 'NEEDS_FURTHER_FIT',
        **score, step=best_saved['step'], feature_critic_sha256=sha(OUT/'feature_critic.pt'), inference_joint_dp_updates=0))
    if not score['passed']: raise RuntimeError('Raw whole-trip actor needs further fitting; checkpoint saved.')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=('dry', 'probe', 'train'), default='dry')
    parser.add_argument('--steps', type=int, default=20000); parser.add_argument('--settings', type=int, default=512)
    parser.add_argument('--resume', action='store_true'); args = parser.parse_args()
    torch.set_num_threads(1); torch.manual_seed(83140); OUT.mkdir(parents=True, exist_ok=True)
    run_hashes = code_hashes(); manifest = dict(status='RUNNING', stage=args.stage, code_sha256=run_hashes,
        started_utc=datetime.now(timezone.utc).isoformat(), real_purchase_rows_used=0,
        critic_role='Frozen successor-value features; final raw-actor V1 determines decoder promotion.')
    runtime.dump(OUT/(args.stage+'_manifest.json'), manifest)
    try:
        training, validation = datasets(args.settings)
        if args.stage == 'dry': dry(training)
        elif args.stage == 'probe': probe()
        else: train(training, validation, args, run_hashes)
        manifest['status'] = 'PASS'
    except BaseException as error: manifest.update(status='FAILED', error=str(error)); raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat(); runtime.dump(OUT/(args.stage+'_manifest.json'), manifest)


if __name__ == '__main__': main()

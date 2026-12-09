"""Policy improvement with known energy/urgency inputs and calibrated values."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
import phase4_runtime as runtime
import numpy as np
import torch
from phase4_io import save_torch
from phase4_energy_actor import EnergyTripPolicy, upgrade_state
from phase4_sigma_replay import update
from phase4_train_sigma_actor import batches, assess
from run_phase4_sigma_test import peak_memory_mb

OUT = runtime.OUT/'energy_actor'; REPLAY = runtime.DATA/'sigma_actor_replay'


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes():
    return {name: sha(runtime.ROOT/'scripts'/name) for name in
        ('phase4_train_energy_actor.py', 'phase4_energy_actor.py', 'phase4_sigma_replay.py',
         'phase4_basket.py', 'phase4_menu_economics.py', 'phase4_sigma_actor.py', 'phase4_io.py')}


def records(kind, limit=None):
    result = {}
    for j in (2, 3):
        folder = REPLAY/(kind+'_'+str(j)); meta = json.loads((folder/'manifest.json').read_text())
        if meta['status'] != 'COMPLETE': raise RuntimeError('Policy-improvement replay is incomplete.')
        count = meta['fingerprint']['records']
        if limit is not None: count = min(limit, count)
        result[j] = [torch.load(folder/(str(i)+'.pt'), weights_only=True, map_location='cpu') for i in range(count)]
    return result


def initial(device, broad=False):
    path = OUT/'warm_start.pt'
    if broad and not path.exists():
        old = torch.load(runtime.OUT/'sigma_actor_global/actor_best.pt', weights_only=True, map_location='cpu')
        save_torch(path, dict(state_dict=old['state_dict'], width=old['width'], source_step=old['step'],
                             source_sha256=sha(runtime.OUT/'sigma_actor_global/actor_best.pt')))
    saved = torch.load(path if broad else runtime.OUT/'sigma_actor_test/fit_best.pt', weights_only=True, map_location=device)
    actor = EnergyTripPolicy(saved['width']).to(device); actor.load_state_dict(upgrade_state(actor, saved['state_dict']))
    return actor


def dry():
    collection = records('cpu_dry', 16); actor = initial('cpu')
    optimizer = torch.optim.Adam(actor.parameters(), lr=.0005); rng = np.random.default_rng(93140)
    start = time.perf_counter(); losses = [update(actor, batches(collection, 'cpu', rng), optimizer)[0] for _ in range(3)]
    result = dict(status='PASS', losses=losses, seconds=time.perf_counter()-start,
        peak_cpu_mb=peak_memory_mb(), unique_worlds_per_step=32, states_per_world=64, code_sha256=hashes())
    runtime.dump(OUT/'cpu_dry_run.json', result); print(json.dumps(result), flush=True)


def probe():
    cpu = json.loads((OUT/'cpu_dry_run.json').read_text())
    if cpu['status'] != 'PASS' or cpu['code_sha256'] != hashes(): raise RuntimeError('Run the current energy-coordinate CPU path first.')
    collection = records('cpu_dry', 16); actor = initial('cuda')
    optimizer = torch.optim.Adam(actor.parameters(), lr=.0005); rng = np.random.default_rng(93140)
    torch.cuda.reset_peak_memory_stats(); start = time.perf_counter()
    losses = [update(actor, batches(collection, 'cuda', rng), optimizer)[0] for _ in range(5)]
    torch.cuda.synchronize()
    result = dict(status='PASS', losses=losses, seconds=time.perf_counter()-start,
        peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2, code_sha256=hashes())
    runtime.dump(OUT/'gpu_probe.json', result); print(json.dumps(result), flush=True)


def train(args, run_hashes):
    checked = json.loads((OUT/'gpu_probe.json').read_text())
    if checked['status'] != 'PASS' or checked['code_sha256'] != run_hashes: raise RuntimeError('Run the measured energy actor probe before scaling.')
    training = records('training'); validation = records('validation')
    actor = initial('cuda', broad=True); optimizer = torch.optim.Adam(actor.parameters(), lr=.0005)
    first = 0; best = float('inf'); history = []; prior_seconds = 0.; rng = np.random.default_rng(93140)
    if args.resume:
        saved = torch.load(OUT/'actor_training.pt', weights_only=True, map_location='cuda')
        if saved['code_sha256'] != run_hashes: raise RuntimeError('Energy actor source changed; preserve this run before revising it.')
        actor.load_state_dict(saved['state_dict']); optimizer.load_state_dict(saved['optimizer']); first = saved['step']
        rng.bit_generator.state = saved['rng_state']; history = json.loads((OUT/'training_history.json').read_text())
        prior_seconds = history[-1]['seconds']; best = min(r['selection_score'] for r in history)
    start = time.perf_counter()
    for step in range(first+1, args.steps+1):
        loss, norm = update(actor, batches(training, 'cuda', rng), optimizer)
        for group in optimizer.param_groups: group['lr'] = .0005*(.2+.8*(1-step/args.steps))
        if step == first+1 or step % 500 == 0 or step == args.steps:
            score = assess(actor, validation, 'cuda', 32); fit = assess(actor, training, 'cuda', 8)
            selection = sum(r['mean_tv']+r['percentile95_tv'] for r in score['by_products'].values())
            row = dict(step=step, policy_kl=loss, gradient_norm=norm, validation=score, training_fit=fit,
                selection_score=selection, seconds=prior_seconds+time.perf_counter()-start)
            history.append(row); runtime.dump(OUT/'training_history.json', history)
            print(json.dumps({k: v for k, v in row.items() if k not in ('validation', 'training_fit')} |
                             dict(validation=score['by_products'], training_fit=fit['by_products'])), flush=True)
            saved = dict(state_dict=actor.state_dict(), width=actor.width, version=actor.version, step=step,
                optimizer=optimizer.state_dict(), rng_state=rng.bit_generator.state, code_sha256=run_hashes,
                source_feature_critic_sha256=sha(runtime.OUT/'sigma_actor_global/feature_critic.pt'))
            save_torch(OUT/'actor_training.pt', saved)
            if selection < best: best = selection; save_torch(OUT/'actor_best.pt', saved)
            if score['passed'] and fit['passed']: break
    saved = torch.load(OUT/'actor_best.pt', weights_only=True, map_location='cuda'); actor.load_state_dict(saved['state_dict'])
    score = assess(actor, validation, 'cuda', 32)
    runtime.dump(OUT/'actor_validation.json', dict(status='PASS' if score['passed'] else 'NEEDS_FURTHER_FIT', **score, step=saved['step']))
    if not score['passed']: raise RuntimeError('Energy-coordinate actor requires further correction; checkpoint preserved.')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=('dry', 'probe', 'train'), default='dry')
    parser.add_argument('--steps', type=int, default=20000); parser.add_argument('--resume', action='store_true'); args = parser.parse_args()
    torch.set_num_threads(1); torch.manual_seed(93140); OUT.mkdir(parents=True, exist_ok=True)
    run_hashes = hashes(); manifest = dict(status='RUNNING', stage=args.stage, code_sha256=run_hashes,
        started_utc=datetime.now(timezone.utc).isoformat(), real_purchase_rows_used=0)
    runtime.dump(OUT/(args.stage+'_manifest.json'), manifest)
    try:
        if args.stage == 'dry': dry()
        elif args.stage == 'probe': probe()
        else: train(args, run_hashes)
        manifest['status'] = 'PASS'
    except BaseException as error: manifest.update(status='FAILED', error=str(error)); raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat(); runtime.dump(OUT/(args.stage+'_manifest.json'), manifest)


if __name__ == '__main__': main()

"""Evaluation-only gauge-fixed errors, split by CURRENT-stock runout ties.

The fixed sample is drawn before training, uniformly over candidates and then
over stocks within each reporting stratum. Both splits use the same protocol.
Quality-rejected fits are counted, not replaced. This module never supplies a
training target or a loss weight. K recovery continues to use all histories.
"""
import argparse
import hashlib
import io
import json
import time

import numpy as np
import torch

import phase4_runtime as rt
from phase4_conditioned_runout import ConditionedRunoutPolicy, single_conditions
from phase4_distillation_data import Targets, load_world
from phase4_io import save_torch
from phase4_projection_distillation_loss import loss
from phase4_projection_gauge import canonical, quality

OUT = rt.OUT / 'projection_distillation'
EVAL = OUT / 'evaluation_only'
HELDOUT = tuple(range(1550931, 1550935)) + tuple(range(1551931, 1551935))
SAMPLE_SEED = 20261212
ATTEMPTS_PER_STRATUM = 16


def ties(inventory, world):
    cover = inventory.numpy() / world['context'][0, :, 4].numpy()
    return (np.isclose(cover, cover.min(-1, keepdims=True), atol=1e-10,
                       rtol=0).sum(-1) >= 2)


def specification():
    training = [r['seed'] for r in json.loads((OUT / 'target_worlds.json').read_text())['worlds']]
    if set(training).intersection(HELDOUT):
        raise RuntimeError('Evaluation worlds entered distillation training')
    spec = dict(sample_seed=SAMPLE_SEED, attempts_per_world_per_stratum=ATTEMPTS_PER_STRATUM,
                training=sorted(training), heldout=list(HELDOUT),
                tie_definition='At least two current stock/usage values equal their minimum within 1e-10',
                sampling='Uniform candidate, uniform stock within the requested stratum, uniform price regime; with replacement',
                rejection='Identical frozen target quality mask; rejected attempts counted and not replaced',
                purpose='Reporting only; neither sample balancing nor tie status affects training weights',
                historical_exposure='The eight held-out worlds were seen by the warm-start network, but excluded from distillation')
    path = EVAL / 'specification.json'
    if path.exists() and json.loads(path.read_text()) != spec:
        raise RuntimeError('Fixed evaluation specification changed')
    rt.dump(path, spec)
    return spec


def build_world(seed, split, targets):
    from train_phase4_extended_runout import cohort
    from diagnose_phase4_free_projection_recovery import teacher
    from generate_phase4_distillation_targets import baselines

    path = EVAL / 'worlds' / f'{split}_{seed}.pt'
    if path.exists():
        return torch.load(path, weights_only=True, map_location='cpu')['summary']
    start = time.perf_counter()
    rng = np.random.default_rng([SAMPLE_SEED, seed])
    training = split == 'training'
    if training:
        spec = next(r for r in json.loads((OUT / 'target_worlds.json').read_text())['worlds'] if r['seed'] == seed)
        group = torch.load(spec['path'], weights_only=True, map_location='cpu')
    else:
        group = cohort(seed, 3, 4, 'cpu', 'training_history')
    requests = []
    for flag in (True, False):
        for _ in range(ATTEMPTS_PER_STRATUM):
            requests.append((int(rng.integers(len(group['records']))), flag,
                             int(rng.integers(3)), float(rng.random())))
    worlds = {}
    rows = []
    for candidate in sorted({r[0] for r in requests}):
        if training:
            saved = torch.load(OUT / f'candidates/{seed}_{candidate}.pt', weights_only=True, map_location='cpu')
            world, inventory = saved['world'], saved['inventory']
        else:
            record = teacher(group['records'][candidate])
            world, inventory = record['world'], record['inventory']
            base_tables, covers = baselines(record)
        worlds[candidate] = world
        mask = ties(inventory, world)
        for _, flag, price, quantile in [r for r in requests if r[0] == candidate]:
            states = np.flatnonzero(mask == flag)
            meta = dict(seed=seed, candidate=candidate, price=price, tied=flag)
            if not len(states):
                rows.append(dict(meta, accepted=False, reason='stratum_absent'))
                continue
            state = int(states[min(int(quantile * len(states)), len(states) - 1)])
            if training:
                key = f'{seed}:{candidate}:{price}:{state}'
                old = targets.db.execute('SELECT accepted,payload,metrics FROM targets WHERE id=?', (key,)).fetchone()
                if old is None:
                    raise RuntimeError(f'Complete training target missing: {key}')
                accepted, payload, metrics = old
                detail = json.loads(metrics)
                target = None
                if accepted:
                    with np.load(io.BytesIO(payload), allow_pickle=False) as a:
                        target = {k: a[k] for k in a.files}
            else:
                teacher_logs = record['teacher_logs'][price, state].numpy()
                valid = np.flatnonzero(np.isfinite(teacher_logs))
                base = base_tables[price][state][valid]
                from phase4_free_history_projection import fit
                fitted = fit(teacher_logs[valid], base, covers[state][valid],
                             zero_K=float(world['shared'][0]) == 0)
                accepted = fitted['TV'] <= 1e-6 if fitted['zero_K'] else quality(fitted)
                if fitted['zero_K'] and not accepted:
                    raise RuntimeError('Independent K=0 reference identity failed')
                detail = {k: fitted[k] for k in ('TV', 'cycles', 'marginal_residual', 'log_marginal_residual')}
                target = None
                if accepted:
                    gauge = canonical(fitted, base)
                    target = dict(G=gauge['G'], minimums=fitted['features'][0]['values'][:, 0],
                                  stock=inventory[state].numpy())
                    for item in range(3):
                        target[f'phi{item}'] = gauge['phi'][item]
                        target[f'phi_values{item}'] = fitted['features'][item + 1]['values']
            rows.append(dict(meta, state=state, accepted=bool(accepted), target=target,
                             reason='accepted' if accepted else 'target_quality_rejection', quality=detail))
    summary = dict(seed=seed, split=split, attempts=len(rows), accepted=sum(r['accepted'] for r in rows),
                   seconds=time.perf_counter() - start)
    from phase4_history_data import primitive_cache
    save_torch(path, primitive_cache(dict(worlds=worlds, rows=rows, summary=summary)))
    return summary


def report(actor, device, checkpoint_hash, output):
    spec = specification()
    rows = []
    with torch.no_grad():
        for split in ('training', 'heldout'):
            for seed in spec[split]:
                cache = EVAL / 'worlds' / f'{split}_{seed}.pt'
                if not cache.exists():
                    raise RuntimeError(f'Missing fixed evaluation sample: {cache}')
                data = torch.load(cache, weights_only=True, map_location='cpu')
                for world in data['worlds'].values():
                    single_conditions(world)
                for r in data['rows']:
                    row = {k: v for k, v in r.items() if k != 'target'}
                    row['split'] = split
                    if r['accepted']:
                        world = {k: v.to(device) for k, v in data['worlds'][r['candidate']].items()}
                        stock = torch.tensor(r['target']['stock'][None], dtype=torch.float32, device=device)
                        _, metrics = loss(actor, world, stock, torch.tensor([r['price']], device=device), r['target'])
                        row.update(metrics)
                    rows.append(row)
    strata = {}
    for split in ('training', 'heldout'):
        strata[split] = {}
        for label, flag in (('tied', True), ('untied', False)):
            attempted = [r for r in rows if r['split'] == split and r['tied'] == flag]
            valid = [r for r in attempted if r['accepted']]
            per_world = []
            for seed in spec[split]:
                selected = [r for r in valid if r['seed'] == seed]
                per_world.append(dict(seed=seed, accepted=len(selected),
                                      G_MSE_sigma2=float(np.mean([r['G_MSE'] for r in selected])) if selected else None,
                                      phi_MSE_sigma2=float(np.mean([r['phi_MSE'] for r in selected])) if selected else None))
            represented = [r for r in per_world if r['accepted']]
            strata[split][label] = dict(attempted=len(attempted), accepted=len(valid),
                quality_rejected=sum(r['reason'] == 'target_quality_rejection' for r in attempted),
                absent_stratum=sum(r['reason'] == 'stratum_absent' for r in attempted),
                G_RMSE_sigma=float(np.sqrt(np.mean([r['G_MSE_sigma2'] for r in represented]))) if represented else None,
                phi_RMSE_sigma=float(np.sqrt(np.mean([r['phi_MSE_sigma2'] for r in represented]))) if represented else None,
                aggregation='Equal weight per represented world, then root mean squared state error', worlds=per_world)
    decision = json.loads((OUT / 'evaluation_decision_rule.json').read_text())
    result = dict(status='COMPLETE', checkpoint_sha256=checkpoint_hash, strata=strata,
                  decision_rule=decision, rows=rows, reporting_only=True,
                  training_weights_changed=False, K_recovery_uses_all_histories=True)
    rt.dump(output, result)
    return strata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('pilot', 'build', 'report'), required=True)
    parser.add_argument('--checkpoint')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    spec = specification()
    if args.stage == 'report':
        from pathlib import Path
        if not args.checkpoint:
            raise ValueError('An explicit checkpoint is required')
        path = Path(args.checkpoint)
        checkpoint = torch.load(path, weights_only=True, map_location='cpu')
        actor = ConditionedRunoutPolicy(checkpoint['width'])
        actor.load_state_dict(checkpoint['state_dict'], strict=True)
        print(json.dumps(report(actor, 'cpu', hashlib.sha256(path.read_bytes()).hexdigest(),
                                EVAL / f'errors_{path.stem}.json')), flush=True)
        return
    targets = Targets()
    summaries = []
    for split in ('heldout', 'training'):
        seeds = spec[split][:1] if args.stage == 'pilot' else spec[split]
        for seed in seeds:
            summaries.append(build_world(seed, split, targets))
            rt.dump(EVAL / 'progress.json', dict(stage=args.stage, completed=summaries))
    rt.dump(EVAL / f'{args.stage}.json', dict(status='PASS' if args.stage == 'pilot' else 'COMPLETE', worlds=summaries))
    print(json.dumps(summaries), flush=True)


if __name__ == '__main__':
    main()

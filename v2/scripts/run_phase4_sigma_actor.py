"""Shared CPU actor learning before broader actor RL replay."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
import phase4_runtime as runtime
import torch
from phase4_sigma_critic import SigmaCritic
from phase4_sigma_actor import SigmaTripPolicy, cache_future, policy_table
from run_phase4_sigma_test import make_workspaces, peak_memory_mb

OUT = runtime.OUT/'sigma_actor_test'


def hashes():
    return {name: hashlib.sha256((runtime.ROOT/'scripts'/name).read_bytes()).hexdigest()
            for name in ('phase4_sigma_actor.py', 'run_phase4_sigma_actor.py', 'phase4_sigma_critic.py')}


@torch.no_grad()
def assess(actor, critic, workspaces):
    records = []
    for i, m in enumerate(workspaces):
        p, _ = policy_table(actor, critic, m, m['actor_future'])
        score = float((p[:, :, m['reference_indices']]-m['reference']).abs().sum(-1).mean()/2)
        records.append(dict(world=i, products=m['world']['money'].shape[1], mean_tv=score))
    return dict(passed=all(r['mean_tv'] < .03 for r in records),
        mean_tv=sum(r['mean_tv'] for r in records)/len(records),
        worst_world_tv=max(r['mean_tv'] for r in records), records=records)


def update(actor, critic, workspaces, optimizer):
    optimizer.zero_grad(); objective = 0.
    for m in workspaces:
        _, logs = policy_table(actor, critic, m, m['actor_future'])
        clean = torch.where(torch.isfinite(logs), logs, 0)
        loss = (-(m['teacher']*clean).sum(-1).mean()-m['entropy'])/len(workspaces)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite shared actor objective.')
        loss.backward(); objective += float(loss.detach())
    if not all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None):
        raise RuntimeError('Nonfinite shared actor gradient.')
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 10); optimizer.step()
    return objective


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=('dry', 'fit'), default='dry')
    parser.add_argument('--steps', type=int, default=3000); args = parser.parse_args()
    torch.set_num_threads(1); torch.manual_seed(83140); OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/(args.stage+'_manifest.json')
    manifest = dict(status='RUNNING', started_utc=datetime.now(timezone.utc).isoformat(),
        device='CPU', shared_actor_networks=1, fixed_worlds=8, code_sha256=hashes(),
        training_target='Own simulator maximum-entropy policy improvement replay; independent oracle used only for assessment.',
        inference_joint_dp_updates=0)
    runtime.dump(path, manifest); started = time.perf_counter()
    try:
        if args.stage == 'fit':
            dry = json.loads((OUT/'dry_manifest.json').read_text())
            if dry['status'] != 'PASS' or dry['code_sha256'] != hashes(): raise RuntimeError('Run the current actor CPU dry path first.')
        saved = torch.load(runtime.OUT/'sigma_policy_test/best_critic.pt', weights_only=True, map_location='cpu')
        critic = SigmaCritic(saved['width']); critic.load_state_dict(saved['state_dict']); critic.eval()
        for p in critic.parameters(): p.requires_grad_(False)
        workspaces = make_workspaces()
        for m in workspaces: m['actor_future'] = cache_future(critic, m)
        actor = SigmaTripPolicy(64); optimizer = torch.optim.Adam(actor.parameters(), lr=.001)
        initial = assess(actor, critic, workspaces); history = []; best = float('inf')
        steps = 3 if args.stage == 'dry' else args.steps; training_started = time.perf_counter()
        for step in range(1, steps+1):
            loss = update(actor, critic, workspaces, optimizer)
            if step == 1 or step % 100 == 0 or step == steps:
                score = assess(actor, critic, workspaces)
                row = dict(step=step, policy_kl=loss, seconds=time.perf_counter()-training_started, **score)
                history.append(row); runtime.dump(OUT/(args.stage+'_history.json'), history)
                print(json.dumps({k: v for k, v in row.items() if k != 'records'}), flush=True)
                if score['worst_world_tv'] < best:
                    best = score['worst_world_tv']
                    torch.save(dict(state_dict=actor.state_dict(), width=64, version=actor.version,
                                    step=step, score=score), OUT/(args.stage+'_best.pt'))
                if args.stage == 'fit' and score['passed']: break
        manifest.update(status='PASS' if args.stage == 'dry' or score['passed'] else 'NEEDS_FURTHER_FIT',
            initial=initial, final=score, step=step, training_seconds=time.perf_counter()-training_started,
            seconds=time.perf_counter()-started, peak_working_set_mb=peak_memory_mb())
        if manifest['status'] == 'NEEDS_FURTHER_FIT': raise RuntimeError('The shared actor still needs fitting; weights saved.')
    except BaseException as error:
        if manifest['status'] == 'RUNNING': manifest['status'] = 'FAILED'
        manifest['error'] = str(error); raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat(); runtime.dump(path, manifest)


if __name__ == '__main__': main()

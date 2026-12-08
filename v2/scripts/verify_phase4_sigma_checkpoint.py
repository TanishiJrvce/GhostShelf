"""Reload the passing eight-world checkpoint and verify the current evaluator."""
import hashlib
import json
import time
from datetime import datetime, timezone
import phase4_runtime as runtime
import torch
from phase4_sigma_critic import SigmaCritic
from run_phase4_sigma_test import make_workspaces, assess, OUT, fingerprint, peak_memory_mb


def main():
    torch.set_num_threads(1); started = time.perf_counter()
    saved = torch.load(OUT/'best_critic.pt', map_location='cpu', weights_only=True)
    critic = SigmaCritic(saved['width']); critic.load_state_dict(saved['state_dict'])
    current = assess(critic, make_workspaces())
    if not current['passed']:
        raise RuntimeError('Reloaded eight-world checkpoint fails the requested 0.03 gate.')
    difference = max(abs(a['exact_reference_mean_tv']-b['exact_reference_mean_tv'])
                     for a, b in zip(current['records'], saved['score']['records']))
    if difference > 1e-10:
        raise RuntimeError('Checkpoint evaluation differs from the saved experiment: '+str(difference))
    report = dict(status='PASS', checked_utc=datetime.now(timezone.utc).isoformat(), step=saved['step'],
        score=current, maximum_saved_score_difference=difference, code_sha256=fingerprint(),
        checkpoint_sha256=hashlib.sha256((OUT/'best_critic.pt').read_bytes()).hexdigest(),
        training_source='results/p4/sigma_policy_test/training_source',
        note='The post-run API guard rejects legacy K-scaled evaluation; learned computations and weights are unchanged.',
        peak_cpu_working_set_mb=peak_memory_mb(), seconds=time.perf_counter()-started)
    runtime.dump(OUT/'checkpoint_verification.json', report)
    print(json.dumps({k: v for k, v in report.items() if k not in ('score', 'code_sha256')}, indent=2))


if __name__ == '__main__':
    main()

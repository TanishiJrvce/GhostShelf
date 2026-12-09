"""Render the requested sigma-policy test from its saved numerical evidence."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/p4/sigma_policy_test'


def main():
    fit = json.loads((OUT/'eight_world_fit.json').read_text())
    checked = json.loads((OUT/'checkpoint_verification.json').read_text())
    worlds = json.loads((OUT/'fixed_worlds.json').read_text())
    if fit['status'] != 'EIGHT_WORLD_FIT_PASS' or checked['status'] != 'PASS':
        raise RuntimeError('The requested fit and checkpoint verification must pass before reporting success.')
    rows = checked['score']['records']
    mean = sum(r['exact_reference_mean_tv'] for r in rows)/len(rows)
    table = '\n'.join(f"| {r['world']} | {r['products']} | {r['exact_reference_mean_tv']:.8f} |" for r in rows)
    minimum = min(w['true_effect_sigma_abs_max'] for w in worlds)
    maximum = max(w['true_effect_sigma_abs_max'] for w in worlds)
    test_log = (OUT/'cpu_tests.log').read_text()
    test_count = int(re.search(r'Ran (\d+) tests', test_log)[1])
    report = f'''# Requested Phase 4 sigma-unit / policy-only test

**PASS on all eight fixed training worlds.** A single shared critic reaches mean action-distribution TV {mean:.8f} versus the independent exact solver; the worst world is {checked['score']['worst_world_tv']:.8f}. Every world is below the owner's 0.03 threshold. This is a training-fit test, not held-out validation or a completed Phase 4 decoder.

| Fixed world | Products | Mean TV versus exact solver |
|---|---:|---:|
{table}

The model passed after {fit['steps']:,} optimizer updates. Training took {fit['training_seconds']:.2f} seconds ({fit['training_seconds']/60:.2f} minutes); total fit elapsed time was {fit['seconds']:.2f} seconds and peak CPU working set was {fit['peak_cpu_working_set_mb']:.2f} MB. No GPU training or 512-world training was performed.

## What was tested

- The critic predicts the K-induced continuation effect directly in sigma units: `V = V0 + sigma * g`. There is no K/sigma learned-output amplification. Subtracting the same network's K=0 output enforces the independent-product limit continuously; price-specific zero-stock centering removes irrelevant offsets.
- Every learned head is free of `1/(1-beta)` output multipliers. The phase head is added directly. The count head uses a bounded trip-frequency difference rather than a horizon-sized discounted count. Economic discounting remains in the simulator and known continuation calculation.
- Training uses only policy agreement (KL/cross-entropy) with the known-model maximum-entropy planner. There is no value-level loss or pretraining. Planner labels agree with the independently implemented exact solver within the explicit reference check.
- Each update covers 32 balanced draws from the eight fixed worlds: four copies of every world. Since all states/actions are evaluated, repeated draws are coalesced into the mathematically identical full-eight-world mean gradient. There are **eight unique worlds**, not 32 independent worlds, in this fitting test. A larger-world training run must use 32 actual world draws per update.
- All eight worlds share one width-96 network, with Adam learning rate 0.001 for all heads and seed 97314. The worlds are indices 1–4 from each of the two-/three-product training generators (seeds 107316/107317), use the original capacity 2–4 domain, include all five menu types, and have nonzero shared K. There is no world-specific network, embedding or lookup-table parameter.

Known immediate menu costs, feasible actions, shared trip charges, physical transitions, beta and economic sigma were retained. Prediction evaluates learned continuation effects once; it performs no joint policy iteration. Model features derived from fixed independent baselines and grid physics are cached; learned computations and gradients remain live.

Sigma units do not force numerical outputs to magnitude one: the exact stock-centered effects in these worlds have per-world maxima ranging from {minimum:.2f} to {maximum:.2f} sigma units. Outputs were not clipped to [-1,1]. The test removes artificial output gain without imposing a false bound on the economic value effect.

## Verification and saved state

The successful checkpoint is [best_critic.pt](../results/p4/sigma_policy_test/best_critic.pt). It was reloaded and all eight exact-reference scores reproduced with maximum difference {checked['maximum_saved_score_difference']}. [Fit evidence](../results/p4/sigma_policy_test/eight_world_fit.json), [history](../results/p4/sigma_policy_test/fit_history.json), [world definitions](../results/p4/sigma_policy_test/fixed_worlds.json), [reload evidence](../results/p4/sigma_policy_test/checkpoint_verification.json).

The code executed during training is preserved under `results/p4/sigma_policy_test/training_source`, matching the recorded experiment hashes. A post-run API guard now rejects the legacy K-scaled table evaluator, which would otherwise multiply sigma-unit outputs by the wrong scale. The guard changes no learned calculation or parameter; the reload verification confirms unchanged results with the current code. Use the critic's `forward` or `phase4_sigma_critic.value_table` API.

All {test_count} Phase 4 CPU fixture tests passed after this change, including cached/direct value-and-gradient agreement, money-scale invariance, the exact K=0 limit, unamplified unit head output and rejection of the incompatible legacy evaluator. These fixtures do not establish unseen-world accuracy. [Captured test summary](../results/p4/sigma_policy_test/cpu_tests.log).

From the repository root, reproduce this test with the existing isolated environment:

```powershell
& 'C:\\Users\\jtani\\miniconda3\\python.exe' v2/scripts/run_phase4_sigma_test.py --stage dry
& 'C:\\Users\\jtani\\miniconda3\\python.exe' v2/scripts/run_phase4_sigma_test.py --stage fit --steps 3000
& 'C:\\Users\\jtani\\miniconda3\\python.exe' v2/scripts/verify_phase4_sigma_checkpoint.py
```

The original failed broad critic and historical hybrid artifacts remain unchanged. This combined test shows that the revised parameterization/training can fit a shared set of eight worlds; it does not isolate which individual change caused the improvement. The next test is generalization under broader shared training, followed by the compressed actor's independent probability/sequence V1. Conditioning on observed trip weeks was not used in this experiment.
'''
    (ROOT/'docs/phase4_sigma_policy_test.md').write_text(report, encoding='utf-8', newline='\n')
    active = ROOT/'ACTIVE_BUILD.md'
    previous = active.read_text(encoding='utf-8')
    marker = '# Earlier audit and build state'
    if marker in previous:
        previous = previous.split(marker, 1)[1].lstrip()
    active.write_text(f'''# Current continuation

The owner's sigma-unit, policy-only critic test **PASSED on eight fixed training worlds**, with one shared network. Exact-reference average TV is {mean:.8f}, worst-world TV {checked['score']['worst_world_tv']:.8f}; all eight are below 0.03 after {fit['steps']} CPU updates. See [the test report](docs/phase4_sigma_policy_test.md) and `results/p4/sigma_policy_test`. No training job is active. No 512-world run or GPU training was performed for this test.

Active experimental code is `scripts/phase4_sigma_critic.py` and `scripts/run_phase4_sigma_test.py`; reloaded checkpoint verification is `scripts/verify_phase4_sigma_checkpoint.py`. Predictions use `V0 + sigma*g`, without learned horizon multipliers or a value-level training phase. Each step covers all eight worlds, equivalent to 32 balanced repeated draws; cached duplicates avoid redundant computation. The old K-scaled table helper is explicitly incompatible with this critic.

This establishes shared training fit, not unseen-world V1 or a passing compressed actor. The new checkpoint is not frozen as the completed decoder. The next build test is broader policy-only training with actual 32-world batches and held-out validation, then actor probability/sequence validation. The original failed broad run and historical limited hybrid remain preserved. No switch to conditioning on observed trips has occurred. Existing project architecture and phase boundaries still apply.

{marker}

{previous.rstrip()}
''', encoding='utf-8', newline='\n')
    print(json.dumps(dict(status='PASS', exact_mean_tv=mean, worst_world_tv=checked['score']['worst_world_tv'],
                          report='docs/phase4_sigma_policy_test.md'), indent=2))


if __name__ == '__main__':
    main()

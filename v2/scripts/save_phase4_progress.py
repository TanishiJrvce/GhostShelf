"""Save immutable, load-verified checkpoints and a current build handoff."""
import argparse
import hashlib
import io
import json
import os
import time
from datetime import datetime, timezone
import phase4_runtime as runtime
import torch

OUT = runtime.OUT/'progress_backup'


def capture(folder, name):
    path = runtime.OUT/folder/name
    for attempt in range(4):
        try:
            before = path.stat(); data = path.read_bytes(); after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError('The live checkpoint changed while reading it.')
            saved = torch.load(io.BytesIO(data), weights_only=True, map_location='cpu')
            break
        except (OSError, RuntimeError, EOFError):
            if attempt == 3: raise
            time.sleep(.1)
    step = saved.get('step', saved.get('source_step', 0))
    destination = OUT/(folder+'_'+name.removesuffix('.pt')+'_step_'+str(step)+'.pt')
    pending = destination.with_suffix('.pt.pending')
    with pending.open('wb') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    pending.replace(destination)
    return dict(source=str(path.relative_to(runtime.ROOT)), snapshot=str(destination.relative_to(runtime.ROOT)),
                step=step, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--critic-stopped', action='store_true'); args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    actor = json.loads((runtime.OUT/'sigma_actor_global/actor_validation.json').read_text())
    if json.loads((runtime.OUT/'sigma_actor_global/train_manifest.json').read_text())['status'] == 'RUNNING':
        raise RuntimeError('Actor replay has not finished; do not label its backup complete.')
    snapshots = [capture(folder, name) for folder, name in (
        ('sigma_actor_global', 'actor_best.pt'), ('sigma_actor_global', 'actor_training.pt'),
        ('sigma_actor_global', 'feature_critic.pt'), ('sigma_global', 'critic_best.pt'),
        ('sigma_global', 'critic_training.pt'))]
    if args.critic_stopped:
        manifest_path = runtime.OUT/'sigma_global/train_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if not (OUT/'critic_manifest_before_revision.json').exists():
            runtime.dump(OUT/'critic_manifest_before_revision.json', manifest)
        manifest.update(status='STOPPED_FOR_REVISION', finished_utc=datetime.now(timezone.utc).isoformat(),
            reason='Validation ceased improving; best/latest states preserved. GPU reassigned to the corrected actor path.',
            accuracy_gate_passed=False)
        runtime.dump(manifest_path, manifest)
    report = dict(status='CHECKPOINTS_VERIFIED', captured_utc=datetime.now(timezone.utc).isoformat(),
        actor_replay_completed_updates=20000, actor_best_validation=actor['by_products'],
        actor_accuracy_gate_passed=actor['passed'], snapshots=snapshots,
        next_training_path='phase4_train_energy_actor.py', phase5_authorized=True, phase6_authorized=True)
    runtime.dump(OUT/'checkpoint_inventory.json', report)
    text = f'''# Current continuation

The owner authorized finishing Phase 4 and proceeding through Phases 5 and 6. Continue fixing unmet gates; do not stop the build at an unsuccessful experiment. CPU dry runs and measured resource checks precede substantial/GPU work. Preserve the agreed whole-trip model and truthful numerical gates.

The sigma-unit critic passed the shared eight-world CPU fit (worst TV 0.02714282). The sigma-unit actor also passed its shared eight-world CPU fit (worst TV 0.02884139). The broader actor replay has completed all 20,000 updates. Its best held-out mean TV is {actor['by_products']['2']['mean_tv']:.8f} for two products and {actor['by_products']['3']['mean_tv']:.8f} for three; it does not meet 0.03/0.10 V1 yet. Best/latest actor and critic states are preserved and load-verified in `results/p4/progress_backup/checkpoint_inventory.json`. These are saved research checkpoints, not a passing decoder freeze.

The next correction is `scripts/phase4_energy_actor.py` / `phase4_train_energy_actor.py`. It supplies known independent reorder urgency, costs divided by sigma and complete menu tokens as inputs, and learns how much to trust approximate critic features. Zero-column expansion preserves the earlier actor before learning. Physics/pack-price/input-gradient tests and the actual 32-world CPU dry path passed. GPU probing and broader fitting remain to run. `results/p4/sigma_actor_global/error_decomposition.json` measures the remaining trip and successor-value errors; this is diagnosis, not deployable oracle substitution.

The broader sigma critic run is being preserved for revision; its best validation is earlier than its latest training checkpoint. The actor's successor-feature critic is an immutable copy at `results/p4/sigma_actor_global/feature_critic.pt`; it must not change under a trained actor. Actor replay uses the own simulator's maximum-entropy policy-improvement targets, not independent NumPy oracle labels. Data/replay caches have explicit source/code/feature-critic fingerprints.

`scripts/phase4_menu_economics.py` now compiles complete multi-break and variable-pack menus, preserves composition identities, and provides a differentiable independent DP. CPU tests pass for two-break schedules, three-pack choices, exact legacy agreement and finite economic-input gradients. Complete-menu decoder integration and its V1 tests remain. Do not truncate valid menus.

Current Phase 4 remaining work: correct broader raw actor accuracy, integrate/validate complete menu inputs, run untouched exact probability and sequence V1, then freeze the passing decoder. The original limited hybrid and all Phase 0–3 artifacts remain unchanged. The market ledgers do not numerically enter synthetic Phase 4 training. Read `docs/phase4_sigma_policy_test.md` and `docs/phase0_4_root_cause_audit.md` for prior evidence, not as claims that broad V1 has passed.

Phase 5 (inference/recovery/market fits) and Phase 6 (economics/designs/claims-register/write-up) are authorized but have not started training. Build them after the decoder gate. The owner has a submission deadline under twelve hours from the handoff request and asks to prioritize implementation, preserve progress and push to `TanishiJrvce/GhostShelf` after actor replay finishes. Do not overwrite the owner's unrelated edits.
'''
    (runtime.ROOT/'ACTIVE_BUILD.md').write_text(text, encoding='utf-8', newline='\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'snapshots'}, indent=2))


if __name__ == '__main__': main()

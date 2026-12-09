"""Preserve the superseded energy experiment without removing shared utilities."""
import hashlib
import shutil
from datetime import datetime, timezone
import phase4_runtime as runtime
import torch


def main():
    source = runtime.OUT/'energy_actor'; destination = runtime.OUT/'revisions/energy_actor_v1'
    code = runtime.ROOT/'scripts/revisions/energy_actor_v1'; inventory = []
    for path in sorted(source.iterdir()):
        if path.is_file():
            target = destination/path.name; target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != path.read_bytes(): raise RuntimeError('Existing archive differs: '+str(target))
            shutil.copy2(path, target)
            inventory.append(dict(path=str(target.relative_to(runtime.ROOT)), sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    for name in ('phase4_energy_actor.py', 'phase4_train_energy_actor.py'):
        target = code/name; target.parent.mkdir(parents=True, exist_ok=True); origin = runtime.ROOT/'scripts'/name
        if target.exists() and target.read_bytes() != origin.read_bytes(): raise RuntimeError('Existing source archive differs.')
        shutil.copy2(origin, target)
        inventory.append(dict(path=str(target.relative_to(runtime.ROOT)), sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    steps = {}
    for name in ('actor_best.pt', 'actor_training.pt'):
        saved = torch.load(destination/name, weights_only=True, map_location='cpu')
        if not all(bool(torch.isfinite(v).all()) for v in saved['state_dict'].values()): raise RuntimeError('Archived checkpoint is nonfinite.')
        steps[name] = saved['step']
    runtime.dump(destination/'archive_manifest.json', dict(status='ARCHIVED', utc=datetime.now(timezone.utc).isoformat(),
        reason='Owner requested retiring this experiment. It completed 20000 updates before the stop attempt; no passing freeze.',
        checkpoints_load_verified=True, steps=steps, inventory=inventory,
        original_files_retained=True, shared_utilities_retained_to_preserve_existing_imports=True))
    print('Energy actor archived; best/latest checkpoints load-verified: '+str(steps), flush=True)


if __name__ == '__main__': main()

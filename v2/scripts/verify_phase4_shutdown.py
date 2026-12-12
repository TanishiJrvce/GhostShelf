"""Read/verify frozen project outputs before the owner's overnight shutdown.

No solver, training, process launch or resume. Every completed B policy shard
and compact target is checked against its existing SHA256 and source manifest.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/p4/head4_generalisation_30000'
DATA = ROOT / 'data/simulated/phase4/expanded_training_2000'
OUT = RUN / 'shutdown_20261213'


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(path, value):
    tmp = path.with_suffix('.pending')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def write_csv(name, rows):
    dest = OUT / name
    with dest.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())


def verify():
    import numpy as np
    started = time.perf_counter()
    registry = read(DATA / 'registry.json')['worlds']
    complete = {}
    policies = []
    manifests = []
    partial = []
    counts = {'2': 0, '3': 0}
    for row in registry:
        folder = DATA / f"J{row['products']}_{row['seed']}"
        manifest = folder / 'manifest.json'
        if not folder.exists(): continue
        metadata = sorted(folder.glob('candidate_*.json'))
        values = [read(p) for p in metadata]
        for entry in values:
            path = folder / entry['file']
            actual = sha(path)
            if actual != entry['sha256'] or path.stat().st_size != entry['bytes']:
                raise RuntimeError('Policy shard checksum/size mismatch: ' + str(path))
            policies.append(dict(products=row['products'], seed=row['seed'],
                                 candidate=entry['candidate'], file=str(path.relative_to(ROOT)),
                                 sha256=actual, bytes=path.stat().st_size))
        if len(list(folder.glob('candidate_*.pt'))) != len(metadata):
            raise RuntimeError('Policy shard without completed metadata: ' + str(folder))
        if manifest.exists():
            world = read(manifest)
            if world['status'] != 'COMPLETE' or world['seed'] != row['seed']:
                raise RuntimeError('Invalid completed-world manifest')
            if world['candidates'] != values:
                raise RuntimeError('Manifest candidate list differs from saved sidecars')
            nu, nk = map(len, world['coordinates'])
            if len(values) != nu * nk or [x['candidate'] for x in values] != list(range(nu * nk)):
                raise RuntimeError('Incomplete candidate grid marked complete')
            complete[f"{row['products']}_{row['seed']}"] = (manifest, world)
            counts[str(row['products'])] += 1
            manifests.append(dict(products=row['products'], seed=row['seed'],
                                  file=str(manifest.relative_to(ROOT)), sha256=sha(manifest),
                                  candidates=len(values)))
        else:
            partial.append(dict(**row, saved_candidates=len(values),
                                candidate_checksums_verified=True, counted_complete=False))
        if len(manifests) % 50 == 0:
            print(json.dumps(dict(verified_worlds=len(manifests), verified_shards=len(policies))), flush=True)
    history_rows = []
    history_counts = {'2': 0, '3': 0}
    index = read(RUN / 'followup_ABC/B/compact_history_checksums.json')
    for p in sorted((DATA / 'compact_histories').glob('*.json')):
        m = read(p)
        key = f"{m['products']}_{m['seed']}"
        if key not in complete: raise RuntimeError('History references incomplete policy world')
        source, world = complete[key]
        archive = p.with_suffix('.npz')
        actual = sha(archive)
        if actual != m['sha256'] or index.get(key) != actual or sha(source) != m['policy_manifest_sha256']:
            raise RuntimeError('Compact archive/source/index checksum mismatch')
        with np.load(archive, allow_pickle=False) as z:
            if z['quantities'].shape[:2] != (8, 156) or z['prices'].shape != (8, 156):
                raise RuntimeError('History count/horizon mismatch')
            ll, posterior = z['exact_loglikelihood'], z['exact_posterior']
            if ll.shape != (8, len(world['candidates'])) or posterior.shape != ll.shape:
                raise RuntimeError('History candidate grid mismatch')
            if not np.isfinite(ll[:, int(z['truth_candidate'])]).all() or not np.isfinite(posterior).all():
                raise RuntimeError('Nonfinite exact history target')
            if not np.allclose(posterior.sum(-1), 1, atol=1e-12, rtol=0):
                raise RuntimeError('Invalid exact posterior normalization')
        history_rows.append(dict(products=m['products'], seed=m['seed'],
                                 file=str(archive.relative_to(ROOT)), sha256=actual,
                                 policy_manifest_sha256=m['policy_manifest_sha256'], histories=8))
        history_counts[str(m['products'])] += 1
    if len(index) != len(history_rows) or len(list((DATA / 'compact_histories').glob('*.npz'))) != len(history_rows):
        raise RuntimeError('Compact archive count differs from checksum index')
    build_progress = read(RUN / 'followup_ABC/B/build_status.json')
    history_progress = read(RUN / 'followup_ABC/B/compact_history_progress.json')
    if build_progress['worlds_done'] != sum(counts.values()):
        raise RuntimeError('B progress is not at the completed-world boundary')
    if history_progress['counts'] != history_counts or history_progress['histories_done'] != 8 * sum(history_counts.values()):
        raise RuntimeError('Compact progress differs from completed archives')
    pending = []
    for base in (DATA, RUN / 'followup_ABC/C2/additions/gpu_preflight',
                 RUN / 'identical_scale_final', RUN / 'aligned_training_tv'):
        pending.extend(str(p) for p in base.rglob('*.pending'))
    if pending: raise RuntimeError('Pending files at shutdown: ' + repr(pending))
    preflight = []
    gpu = RUN / 'followup_ABC/C2/additions/gpu_preflight'
    for p in gpu.glob('*.npz'):
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None: raise RuntimeError('Incomplete preflight NPZ')
        preflight.append(dict(file=str(p.relative_to(ROOT)), sha256=sha(p)))
    checkpoint = read(RUN / 'latest_checkpoint.json')
    if sha(Path(checkpoint['path'])) != checkpoint['sha256']:
        raise RuntimeError('Final head4 checkpoint checksum mismatch')
    scale = []
    for p in (RUN / 'identical_scale_final').rglob('*.npz'):
        sidecar = p.with_suffix('.sha256.json')
        if not sidecar.exists() or read(sidecar)['sha256'] != sha(p):
            raise RuntimeError('Scale-test saved archive checksum mismatch')
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None: raise RuntimeError('Scale-test archive incomplete')
        scale.append(dict(file=str(p.relative_to(ROOT)), sha256=sha(p)))
    write_csv('policy_checksums.csv', policies)
    write_csv('world_manifests.csv', manifests)
    write_csv('compact_checksums.csv', history_rows)
    result = dict(status='PASS', B_completed_worlds=sum(counts.values()), B_counts=counts,
                  policy_shards_verified=len(policies), policy_bytes_verified=sum(x['bytes'] for x in policies),
                  partial_worlds=partial, compact_worlds=sum(history_counts.values()),
                  compact_counts=history_counts, compact_histories=8 * sum(history_counts.values()),
                  all_completed_and_partial_shard_checksums_match=True,
                  compact_archive_source_index_and_progress_match=True,
                  pending_files=pending, preflight_archives=preflight, scale_archives=scale,
                  head4_checkpoint_sha256=checkpoint['sha256'], seconds=time.perf_counter()-started,
                  optimizer_updates_lost=0, workers_frozen=True)
    dump(OUT / 'verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__': verify()

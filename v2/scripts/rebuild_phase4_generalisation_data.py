"""Durable data-only job. Reuse retained full policies, rebuild missing ones.

No actor is instantiated or trained. Never launches training upon completion.
"""
import json
import time
from functools import lru_cache
import numpy as np
import torch
import prepare_phase4_generalisation as base
from hold_phase4_system_awake import SystemAwake


@lru_cache(maxsize=1)
def retained(path):
    return torch.load(path,map_location='cpu',weights_only=True)['groups']


def reuse(row):
    if 'history_training/stream' not in row['source'].replace('\\','/'):
        return None
    path=base.OUT/'policies'/f"{row['role']}_{row['products']}_{row['seed']}.pt"
    if path.exists():return None
    start=time.perf_counter()
    groups=retained(row['source']);g=next(g for g in groups if int(g['seed'])==row['seed'])
    if len(g['records'])!=row['candidates']:raise RuntimeError('Retained policy grid differs')
    samples=[]
    for index,r in enumerate(g['records']):
        if float((r['teacher'].sum(-1)-1).abs().max())>1e-10:
            raise RuntimeError('Retained exact policy mass check failed')
        if abs(float(r['occupancy'].sum())-1)>1e-10 or r['stationary_check']['residual']>1e-9:
            raise RuntimeError('Retained exact occupancy check failed')
        base.single_conditions(r['world']);samples.append(base.sample_indices(r,row['seed'],index))
    base.save_torch(path,dict(seed=row['seed'],products=row['products'],coordinates=row['coordinates'],
                    role=row['role'],records=g['records'],samples=samples))
    meta=dict(status='COMPLETE',seed=row['seed'],products=row['products'],role=row['role'],
              grid_sha256=row['grid_sha256'],candidates=len(g['records']),seconds=time.perf_counter()-start,
              bytes=path.stat().st_size,policy_sha256=base.sha(path),device='retained exact CPU tables',
              source=row['source'],reused_without_resolving=True,evaluation_draws_per_candidate_per_measure=32)
    base.dump(path.with_suffix('.json'),meta);return meta


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    check=json.loads((base.OUT/'data_cpu_check.json').read_text())
    precision=json.loads((base.OUT/'timing_gpu_preflight.json').read_text())
    if check['status']!='PASS' or check['source_sha256']!=base.sha(base.__file__) or precision['status']!='PASS':
        raise RuntimeError('Validated CPU data and GPU precision checks required')
    spec=base.inventory()
    # Fresh first, interleaved basket sizes, so their measured generation time
    # is available promptly; no outcomes alter this ordering or the seed list.
    fresh=sorted(spec['fresh'],key=lambda r:(r['seed']%1000000,r['products']))
    rows=fresh+spec['historical']+spec['training'];done=[];start=time.perf_counter()
    with SystemAwake() as awake:
        base.dump(base.OUT/'data_worker.json',dict(status='RUNNING',keep_awake=awake.record,
                  source_sha256=base.sha(__file__),training_started=False,worlds_total=len(rows)))
        try:
            for row in rows:
                meta=reuse(row) or base.build_world(row,'cuda');done.append(meta)
                record=dict(status='RUNNING',worlds_done=len(done),worlds_total=len(rows),
                            fresh_worlds_done=sum(r['role']=='fresh' for r in done),
                            last=meta,seconds=time.perf_counter()-start,training_started=False)
                base.dump(base.OUT/'data_manifest.json',record)
                print(json.dumps(record),flush=True)
                if record['fresh_worlds_done']==32 and not (base.OUT/'fresh_generation_report.json').exists():
                    base.dump(base.OUT/'fresh_generation_report.json',dict(status='COMPLETE',worlds=32,
                              products_counts={str(j):sum(r['role']=='fresh' and r['products']==j for r in done) for j in (2,3)},
                              seconds=sum(r['seconds'] for r in done if r['role']=='fresh'),training_started=False))
            record.update(status='COMPLETE',stop='Data ready; report estimates and WAIT for owner training go-ahead')
            base.dump(base.OUT/'data_manifest.json',record)
            base.dump(base.OUT/'data_worker.json',dict(status='COMPLETE_WAITING_FOR_OWNER',training_started=False,keep_awake=awake.record))
        except BaseException as error:
            base.dump(base.OUT/'data_worker.json',dict(status='FAILED',error=repr(error),training_started=False))
            raise


if __name__=='__main__':main()

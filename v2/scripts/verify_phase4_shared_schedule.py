"""Verify unchanged input/code and RNG schedule from saved checkpoint endpoints.

No actor forward pass or optimizer update is run. Loss identity evidence is
the already saved20-step numerical reference test, not a new unshared run.
"""
import json
from pathlib import Path
import numpy as np
import torch
from diagnose_phase4_fresh_recovery15000 import ROOT,RUN,setup,sha


def main():
    setup();manifest=json.loads((RUN/'manifest.json').read_text());mismatch={n for n,h in manifest['source'].items() if sha(ROOT/'scripts'/n)!=h}
    if mismatch:raise RuntimeError(f'Live learning source changed: {mismatch}')
    inv=json.loads((ROOT/'results/p4/generalisation_copies/inventory.json').read_text());rows=inv['training']+inv['fresh']+inv['historical']
    a=torch.load(RUN/'checkpoints/step_016000.pt',map_location='cpu',weights_only=True,mmap=True)
    b=torch.load(RUN/'checkpoints/step_017000.pt',map_location='cpu',weights_only=True,mmap=True)
    rng=np.random.default_rng();rng.bit_generator.state=a['numpy_rng'];world_counts=a['world_counts'].numpy().copy();candidate_counts=a['candidate_counts'].numpy().copy()
    training={j:[i for i,r in enumerate(rows) if r['role']=='training' and r['products']==j] for j in (2,3)}
    offsets=[];n=0
    for r in rows:
        offsets.append(n if r['role']=='training' else None)
        if r['role']=='training':n+=r['candidates']
    for _ in range(1000):
        for j in (2,3):
            for wi in rng.choice(training[j],16,replace=False):
                ci=int(rng.integers(rows[int(wi)]['candidates']));rng.random(32)
                world_counts[int(wi)]+=1;candidate_counts[offsets[int(wi)]+ci]+=32
    checks=dict(learning_source_hashes_unchanged=not mismatch,numpy_RNG_exact_match=rng.bit_generator.state==b['numpy_rng'],
        world_counts_exact_match=np.array_equal(world_counts,b['world_counts'].numpy()),candidate_counts_exact_match=np.array_equal(candidate_counts,b['candidate_counts'].numpy()),
        torch_RNG_exact_match=torch.equal(a['torch_rng'],b['torch_rng']),cuda_RNG_exact_match=all(torch.equal(x,y) for x,y in zip(a['cuda_rng'],b['cuda_rng'])))
    if not all(checks.values()):raise RuntimeError(f'RNG/schedule verification failed: {checks}')
    parity_path=RUN/'gpu_parity.json'
    if not parity_path.exists():
        candidates=[p for p in RUN.glob('*.json') if 'parity' in p.name]
        parity_path=next((p for p in candidates if json.loads(p.read_text()).get('comparisons')==20),None)
    parity=json.loads(parity_path.read_text()) if parity_path else None
    result=dict(status='PASS',checkpoints=[16000,17000],replayed_updates=1000,checks=checks,
       loss_definition=manifest['configuration']['loss'],batch_worlds=manifest['configuration']['batch_worlds'],batch_examples=manifest['configuration']['batch_states'],
       state_selection='Same immutable occupancy CDF and32 uniform variates per selected candidate. Final NumPy RNG and world/candidate exposure counts match; per-state counts were not replayed in this lightweight check.',
       numerical_reference=({k:parity[k] for k in ('comparisons','max_float64_loss_relative','max_float64_gradient_relative','max_float32_gradient_relative') if k in parity} if parity else None),
       limitation='This verifies code/batch/RNG scheduling and cites the prior numerical-reference test. It does not claim that a second complete unshared GPU trajectory has been run. Training time is logging only, never a sampler/loss/optimizer input.')
    path=RUN/'followup_ABC/scheduling_identity.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()

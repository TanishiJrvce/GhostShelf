"""Explicit, loss-equivalent checkpoint migration; preserve original states."""
import json
import phase4_runtime as rt
import torch
from phase4_io import save_torch
from stream_phase4_runout import hashes,OUT

for device in ('cpu','cuda'):
    check=json.loads((rt.OUT/f'runout_actor/batch_equivalence_{device}.json').read_text())
    if check['status']!='PASS' or check['maximum_optimizer_first_moment_error']>2e-4:raise RuntimeError('Equivalence check has not passed.')
archive=rt.OUT/'runout_actor/revisions/unbatched';inventory={}
for name in ('latest.pt','best.pt'):
    saved=torch.load(archive/name,weights_only=True,map_location='cpu');old=saved['source'];saved['source']=hashes()
    save_torch(OUT/name,saved);inventory[name]=dict(step=saved['step'],prior_source=old,new_source=saved['source'])
rt.dump(OUT/'batch_migration.json',dict(status='PASS',reason='Identical objective and matched-world sampling; batched grouping only.',
    original_checkpoints_preserved=str(archive.relative_to(rt.ROOT)),checkpoints=inventory))
print('Preserved and migrated optimizer/model/RNG checkpoints to equivalent batching.',flush=True)

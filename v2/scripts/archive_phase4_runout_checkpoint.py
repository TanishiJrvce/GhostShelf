"""Preserve local training checkpoints with default-safe metadata and exact tensors."""
import argparse
import hashlib
import numpy as np
import torch
import phase4_runtime as rt
from phase4_history_data import primitive_cache
from phase4_io import save_torch


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',default='results/p4/extended_runout_history/latest.pt')
    ap.add_argument('--destination',default='results/p4/extended_runout_history/checkpoints')
    args=ap.parse_args()
    source=rt.ROOT/args.source
    # Only narrowly allow NumPy scalars in our own locally generated metadata.
    with torch.serialization.safe_globals([np._core.multiarray.scalar,np.dtype,np.dtypes.Float64DType]):
        state=torch.load(source,weights_only=True,map_location='cpu')
    destination=rt.ROOT/args.destination/f'resume_step_{state["step"]:06d}.pt'
    save_torch(destination,primitive_cache(state))
    checked=torch.load(destination,weights_only=True,map_location='cpu')
    if checked['rng_state']!=state['rng_state']:
        raise RuntimeError('Checkpoint RNG changed during archival.')
    for key,value in state['state_dict'].items():
        if not torch.equal(value,checked['state_dict'][key]):
            raise RuntimeError('Checkpoint parameter changed during archival.')
    for key,values in state['optimizer']['state'].items():
        for name,value in values.items():
            if isinstance(value,torch.Tensor) and not torch.equal(value,checked['optimizer']['state'][key][name]):
                raise RuntimeError('Optimizer tensor changed during archival.')
    report=dict(step=state['step'],default_safe_load_passed=True,weights_optimizer_rng_preserved=True,
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),source=str(source),destination=str(destination))
    rt.dump(destination.with_suffix('.json'),report)
    print(report,flush=True)


if __name__=='__main__':main()

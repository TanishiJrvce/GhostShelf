"""Atomic tensor checkpoints; interrupted writes never replace a saved state."""
import os
from pathlib import Path
import torch


def save_torch(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix+'.pending')
    with pending.open('wb') as stream:
        torch.save(value, stream); stream.flush(); os.fsync(stream.fileno())
    pending.replace(path)

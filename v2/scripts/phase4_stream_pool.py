"""Discover completed immutable caches without requiring the full pool."""
from build_phase4_window_cache import cache_path,BASE_SEED
import torch
from functools import lru_cache

@lru_cache(maxsize=2)
def paths_for(products):
    if products==2:
        from build_phase4_window_cache_two import cache_path as path,BASE_SEED as seed
    else:path,seed=cache_path,BASE_SEED
    return tuple(path(seed+i)[0] for i in range(128))

def available(products=3):
    return [p for p in paths_for(products) if p.exists()]

def draw(rng,count=2,products=3):
    paths=available(products)
    if len(paths)<count:raise RuntimeError('Not enough complete history worlds for a distinct batch.')
    return [torch.load(paths[int(i)],map_location='cpu',weights_only=True) for i in rng.choice(len(paths),count,replace=False)]

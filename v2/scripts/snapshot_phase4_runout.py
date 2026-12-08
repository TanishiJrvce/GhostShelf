"""Immutable byte-preserving checkpoint for downstream acceptance runs."""
import argparse
import hashlib
import io
import phase4_runtime as rt
import torch

ap=argparse.ArgumentParser();ap.add_argument('--source',default=str(rt.OUT/'runout_actor/stream/best.pt'));ap.add_argument('--label',default='first_runout');args=ap.parse_args()
from pathlib import Path
content=Path(args.source).read_bytes();saved=torch.load(io.BytesIO(content),weights_only=True,map_location='cpu')
if not all(torch.isfinite(v).all() for v in saved['state_dict'].values()):raise RuntimeError('Snapshot has nonfinite parameters.')
target=rt.OUT/'runout_actor'/f'{args.label}_step{saved["step"]}.pt'
if target.exists() and target.read_bytes()!=content:raise RuntimeError('Immutable checkpoint name collision.')
pending=target.with_suffix('.pending');pending.write_bytes(content);pending.replace(target)
rt.dump(target.with_suffix('.json'),dict(status='LOAD_VERIFIED',step=saved['step'],version=saved['version'],sha256=hashlib.sha256(content).hexdigest(),source=args.source))
print(str(target),flush=True)

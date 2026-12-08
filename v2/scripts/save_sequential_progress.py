"""Immutable, load-verified progress snapshots while fitting continues."""
import hashlib,io
import phase4_runtime as rt
import torch

source=rt.OUT/'sequential_conditional/best.pt'
payload=source.read_bytes();saved=torch.load(io.BytesIO(payload),weights_only=True,map_location='cpu')
if not all(bool(torch.isfinite(v).all()) for v in saved['state_dict'].values()):raise RuntimeError('Nonfinite checkpoint.')
folder=rt.OUT/'sequential_conditional/progress';folder.mkdir(parents=True,exist_ok=True)
target=folder/f'step_{saved["step"]}.pt'
if target.exists() and target.read_bytes()!=payload:raise RuntimeError('Immutable progress snapshot conflicts.')
target.write_bytes(payload)
rt.dump(folder/'latest_inventory.json',dict(status='SAVED_LOAD_VERIFIED',step=saved['step'],sha256=hashlib.sha256(payload).hexdigest(),
    path=str(target.relative_to(rt.ROOT)),decoder_frozen=False,source_training_may_still_be_running=True))
print('Saved and verified sequential checkpoint step '+str(saved['step']),flush=True)

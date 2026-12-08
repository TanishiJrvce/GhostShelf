"""Explicit versioned loader for the two authorized runout coupling forms."""
import phase4_runtime
import torch
from phase4_runout_actor import RunoutPolicy
from phase4_runout_two import RunoutTwoPolicy


def load(path,device='cpu'):
    saved=torch.load(path,weights_only=True,map_location=device)
    classes={RunoutPolicy.version:RunoutPolicy,RunoutTwoPolicy.version:RunoutTwoPolicy}
    if saved.get('version') not in classes:raise ValueError('Unsupported runout checkpoint version.')
    actor=classes[saved['version']](saved['width']).to(device);actor.load_state_dict(saved['state_dict']);actor.eval()
    return actor,saved

"""Pad full cash-menu tensors without dropping tiers or composition choices."""
import phase4_runtime
import torch
from torch.nn.functional import pad
from phase4_energy_actor import menu_cash
from phase4_sigma_replay import collate as classic_collate


def collate(records,selections,device):
    maximum=max(r['action_columns'] for r in records);converted=[]
    for r in records:
        w=dict(r['world']);cash,valid=menu_cash(w)
        w.update(cash=cash,action_valid_by_regime=valid)
        missing=maximum-r['action_columns']
        for key in ('quantities','action_valid','cash','action_valid_by_regime'):
            w[key]=pad(w[key],(0,missing))
        w['pack_counts']=pad(w['pack_counts'],(0,0,0,missing))
        converted.append({**r,'world':w,'future':pad(r['future'],(0,missing)),'action_columns':maximum})
    return classic_collate(converted,selections,device)

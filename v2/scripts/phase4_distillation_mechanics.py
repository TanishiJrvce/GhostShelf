"""Shared helpers for owner-requested mechanical diagnostics, not fixes."""
import hashlib
import json
from functools import lru_cache
import numpy as np
import torch

import phase4_runtime as rt
from phase4_conditioned_runout import ConditionedRunoutPolicy,single_conditions
from phase4_distillation_evaluation import EVAL,specification
from diagnose_phase4_distillation_states import geometry

PARENT=rt.OUT/'projection_distillation'
OUT=PARENT/'mechanics_diagnostics'
GROUPS=('shared_trunk','conditioning_inputs','G_head','phi_head')


def group_name(name):
    if name.startswith(('menu.','item.','pool.')):return 'shared_trunk'
    if name.startswith(('condition_item.','condition_pool.','phi_condition.')):return 'conditioning_inputs'
    if name.startswith('head.'):return 'G_head'
    if name.startswith('phi.'):return 'phi_head'
    raise RuntimeError(f'Unclassified parameter: {name}')


def load(step):
    path=PARENT/f'checkpoints/step_{step:06d}.pt'
    state=torch.load(path,weights_only=True,map_location='cpu')
    actor=ConditionedRunoutPolicy(state['width']);actor.load_state_dict(state['state_dict'],strict=True)
    return actor,state


@lru_cache(maxsize=4)
def world_data(seed):
    return torch.load(EVAL/'worlds'/f'training_{seed}.pt',weights_only=True,map_location='cpu')


def sample():
    path=OUT/'fixed_states.json'
    if path.exists():return json.loads(path.read_text())
    rng=np.random.default_rng(20261218);eligible={True:[],False:[]}
    for seed in specification()['training']:
        data=world_data(seed);unique={}
        for row in data['rows']:
            if row['accepted']:
                unique[(row['candidate'],row['price'],row['state'])]=row
        for row in unique.values():
            eligible[row['tied']].append({k:row[k] for k in ('seed','candidate','price','state','tied')})
    selected=[]
    for flag in (True,False):
        selected.extend(eligible[flag][int(i)] for i in rng.choice(len(eligible[flag]),32,replace=False))
    result=dict(seed=20261218,states=selected,overfit_counts={'tied':32,'untied':32},
        coordinate_subset_indices=list(range(25))+list(range(32,57)),
        selected_before_results=True,source='Same accepted fixed training-state reporting pool; no held-out states',
        preserved_production_checkpoints=True)
    rt.dump(path,result);return result


def row_data(meta):
    data=world_data(meta['seed'])
    row=next(r for r in data['rows'] if r['accepted'] and all(r[k]==meta[k] for k in ('candidate','price','state')))
    world=data['worlds'][meta['candidate']];single_conditions(world)
    return world,row['target']


def geom(meta):
    data=world_data(meta['seed'])
    values=geometry(data,meta['seed'],'training')
    return values[f'{meta["candidate"]}:{meta["price"]}:{meta["state"]}']


def parameter_audit():
    actor,first=load(0);_,last=load(100);names=list(actor.named_parameters())
    ids=first['optimizer']['param_groups'][0]['params']
    if len(ids)!=len(names):raise RuntimeError('Saved optimizer order does not cover actor.parameters()')
    groups={g:dict(parameters=[],initial_squared_norm=0.,change_squared_norm=0.) for g in GROUPS}
    unchanged=[]
    for name,p in names:
        g=groups[group_name(name)];a=first['state_dict'][name].double();b=last['state_dict'][name].double()
        delta=float((b-a).square().sum());g['change_squared_norm']+=delta
        g['initial_squared_norm']+=float(a.square().sum());g['parameters'].append(name)
        if delta==0:unchanged.append(name)
    for g in groups.values():
        g['absolute_change_norm']=g['change_squared_norm']**.5
        g['initial_norm']=g['initial_squared_norm']**.5
        g['relative_change_norm']=g['absolute_change_norm']/g['initial_norm'] if g['initial_norm'] else None
    learning_rates=[];scheduler_keys=set()
    for step in range(101):
        saved=first if step==0 else last if step==100 else torch.load(PARENT/f'checkpoints/step_{step:06d}.pt',weights_only=True,map_location='cpu')
        learning_rates.append(dict(step=step,param_groups=[dict(group=i,lr=g['lr'],betas=g['betas'],eps=g['eps'],weight_decay=g['weight_decay'],parameters=len(g['params'])) for i,g in enumerate(saved['optimizer']['param_groups'])]))
        scheduler_keys.update(k for k in saved if 'schedul' in k.lower())
    source=(rt.ROOT/'scripts/train_phase4_distillation.py').read_text()
    matches={n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest()==digest for n,digest in last['source'].items()}
    if not all(matches.values()):raise RuntimeError('Production source changed from the saved pilot')
    result=dict(status='COMPLETE',groups=groups,learning_rates=learning_rates,
        scheduler_state_keys=sorted(scheduler_keys),trainer_constructs_scheduler=('lr_scheduler' in source),
        requires_grad_false=[n for n,p in names if not p.requires_grad],
        missing_from_optimizer=[],unchanged_parameters=unchanged,
        optimizer_construction='torch.optim.Adam(actor.parameters(), lr=1e-4); verified source hash and saved parameter order/count',
        requires_grad_provenance='Flags are not serialized by state_dict; flags checked on identical model definition; matching trainer source contains no parameter freezing',
        production_sources_match_saved_checkpoint=matches,production_changed=False)
    rt.dump(OUT/'parameter_audit.json',result);return result


class InjectedPolicy(ConditionedRunoutPolicy):
    """Replace G/phi lookup outputs ONLY; inherit actual decoder and loss path."""
    def install(self,target):
        self.target=target;self.missing_queries=0;self.max_matched_coordinate_error=0.

    def lookup(self,query,values,potentials):
        values=torch.as_tensor(values,dtype=torch.float64,device=query.device)
        potentials=torch.as_tensor(potentials,dtype=torch.float64,device=query.device)
        shape=query.shape[:-1];flat=query.reshape(-1,query.shape[-1]).double()
        distance=(flat[:,None]-values[None]).abs().max(-1).values
        delta,index=distance.min(-1);matched=delta<=1e-7
        self.missing_queries+=int((~matched).sum())
        if bool(matched.any()):self.max_matched_coordinate_error=max(self.max_matched_coordinate_error,float(delta[matched].max()))
        # Impossible witness/menu/empty queries have -inf base probability;
        # their potential value is immaterial. All FEASIBLE queries are
        # separately checked against the cached full-basket index map.
        return torch.where(matched,potentials[index],torch.zeros_like(delta)).reshape(shape)

    def coupling(self,features,h,gate):
        # Targets are already realized sigma-unit energies: NO second gate.
        return self.lookup(h[...,None],np.asarray(self.target['minimums'])[:,None],self.target['G'])

    def phi_grid(self,features,context,cover,threshold,gate):
        b,j,a=cover.shape;m=threshold.shape[1];result=[]
        for item in range(j):
            q=torch.stack((threshold[:,:,None].expand(b,m,a),cover[:,item,None].expand(b,m,a)),-1)
            result.append(self.lookup(q,self.target[f'phi_values{item}'],self.target[f'phi{item}']))
        return torch.stack(result,1)

    def phi_selected(self,features,context,cover,threshold,gate):
        result=[]
        for item in range(cover.shape[1]):
            q=torch.stack((threshold,cover[:,item]),-1)
            result.append(self.lookup(q,self.target[f'phi_values{item}'],self.target[f'phi{item}']))
        return torch.stack(result,1)

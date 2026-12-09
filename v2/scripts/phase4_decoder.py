"""Frozen simulation decoder API. Preserve flags alongside every prediction.

The differentiable tensor APIs are the integration point for later inference.
All neural weights stay frozen. Economic policy-evaluation layers retain input
gradients; no observed order is used to update a decoder parameter.
"""
import hashlib,json
import numpy as np
import torch
import phase4_runtime as runtime
from phase4_single import SingleValue,surrogate_policy,economics,policy_from_value
from phase4_basket import TripPolicy,take_world
from phase4_joint import prepare,refine


def domain_flags(context,products=1):
    c=context.detach().cpu().numpy().reshape(-1,32);flags=[]
    if not np.isfinite(c).all():raise ValueError('Economic inputs must be finite.')
    if np.any(c[:,[4,5,6,15,16,17]]<=0) or np.any(c[:,[0,1,2,3]]<0):raise ValueError('Invalid physical usage, capacity, prices, noise or costs.')
    transition=c[:,18:27].reshape(-1,3,3)
    if np.any(transition<0) or not np.allclose(transition.sum(-1),1,atol=1e-6):raise ValueError('Price expectations must be a stochastic transition matrix.')
    if not np.allclose(c[:,27:32].sum(-1),1,atol=1e-6) or np.any((c[:,27:32]<0)|(c[:,27:32]>1)):raise ValueError('A menu family must be specified explicitly.')
    if np.any((c[:,9]<0)|(c[:,9]>=1)) or np.any((c[:,7]<=0)|(c[:,7]>=1)):raise ValueError('Invalid discount or time preference.')
    bounds={0:(0,4),1:(0,1),2:(.02,.2),3:(4,30),4:(.5,4),5:(4,12),6:(.02,.5),7:(.999,.999)}
    if products>1:bounds.update({5:(2,4),4:(.5,2)})
    names={0:'shared_order_cost',1:'line_cost',2:'holding_rate',3:'shortage_cost',4:'potential_usage',5:'capacity',6:'sigma',7:'discount_factor'}
    for column,(low,high) in bounds.items():
        if np.any((c[:,column]<low-1e-7)|(c[:,column]>high+1e-7)):flags.append(names[column]+'_outside_training_range')
    if np.any((c[:,15:18]<.7-1e-6)|(c[:,15:18]>1.3+1e-6)):flags.append('price_multiplier_outside_training_range')
    if products not in (1,2,3):flags.append('basket_size_outside_exact_validated_domain')
    if products>1 and np.any(c[:,5]<4):flags.append('single_baseline_capacity_extrapolation_checked_only_in_small_basket_V1')
    return flags


class FrozenDecoder:
    def __init__(self,device='cpu'):
        self.manifest=json.loads((runtime.OUT/'frozen_decoder.json').read_text())
        if self.manifest['status']!='FROZEN_VALIDATED_DOMAIN':raise RuntimeError('No validated frozen decoder.')
        for name,digest in self.manifest['weights_sha256'].items():
            if hashlib.sha256((runtime.OUT/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen decoder checksum changed: '+name)
        for name,digest in self.manifest['code_sha256'].items():
            if hashlib.sha256((runtime.ROOT/'scripts'/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Frozen decoder implementation changed: '+name)
        self.device=device
        s=torch.load(runtime.OUT/'single_decoder.pt',weights_only=True,map_location=device)
        self.single=SingleValue(s['width']).to(device);self.single.load_state_dict(s['state_dict']);self.single.eval();self.single_depth=s['refinement_steps']
        b=torch.load(runtime.OUT/'basket_decoder.pt',weights_only=True,map_location=device)
        self.actor=TripPolicy(b['width'],b['plans']).to(device);self.actor.load_state_dict(b['state_dict']);self.actor.eval();self.basket_depth=b['refinement_steps']
        for network in (self.single,self.actor):
            for p in network.parameters():p.requires_grad_(False)

    def single_tensor(self,batch,query_stock=None):
        flags=domain_flags(batch['context'])
        policy,logs,value=surrogate_policy(self.single,batch,self.single_depth)
        if query_stock is not None:
            if torch.any(query_stock<0) or torch.any(query_stock>batch['context'][:,5,None]):raise ValueError('Stock violates physical storage bounds.')
            query={**batch,'stocks':query_stock,'state_valid':torch.ones_like(query_stock,dtype=torch.bool)}
            policy,logs=policy_from_value(value,economics(query,grid_size=value.shape[-1]))
        return dict(probabilities=policy,log_probabilities=logs,value=value,
            flags=flags,mode='neural_warm_start_with_soft_policy_refinement')

    def basket_grid(self,world):
        if len(world['money'])!=1:raise ValueError('Use one world per joint planning workspace.')
        j=world['money'].shape[1];flags=domain_flags(world['context'],j)
        if j not in (2,3):raise ValueError('Joint-grid planning is validated for 2–3 products; use scalable_distribution and retain its unvalidated flag for larger baskets.')
        m=prepare(world);policy,logs=refine(self.actor,m,self.basket_depth)
        return dict(probabilities=policy,log_probabilities=logs,inventory=m['inventory'],action_indices=m['actions'],
            flags=flags,mode='model_based_maximum_entropy_RL_with_joint_policy_refinement')

    def scalable_distribution(self,world,stock,price):
        j=world['money'].shape[1]
        flags=domain_flags(world['context'],j)+['raw_actor_accuracy_gate_not_passed']
        return dict(distribution=self.actor.distribution(world,stock,price),flags=flags,mode='unvalidated_scalable_actor')

"""Configuration-selected decoder contract for observed-history likelihoods.

Exact and neural implementations consume the same physical history and
parameter candidates. No hidden inventory is supplied to either decoder.
"""
from copy import deepcopy
from dataclasses import replace
from datetime import date,timedelta
from typing import Protocol
import hashlib,json
import numpy as np
from phase4_complete_reference import solve_reference


def attach_frozen_menus(history,lookup):
    attached={}
    start=date.fromisoformat(history['start'])
    for week in range(history['weeks']):
        # Include all calendar months touched by each weekly observation bin.
        for day in (start+timedelta(days=7*week),start+timedelta(days=7*week+6)):
            month=day.strftime('%Y-%m')
            for product in history['products']:
                key=(history['market'],product['product'],month)
                if key not in lookup:raise KeyError('Missing frozen product-month menu: '+str(key))
                menu=deepcopy(lookup[key])
                candidates=menu.get('price_regimes',[menu])
                if any(m.get('model')=='unresolved' for m in candidates):raise ValueError('Unresolved menu cannot enter inference.')
                attached['|'.join(key)]=menu
    result=deepcopy(history);result['frozen_menus']=attached
    result['menu_sha256']=hashlib.sha256(json.dumps(attached,sort_keys=True).encode()).hexdigest()
    result['menu_resolution']='ATTACHED_COMPLETE_FROZEN_RECORDS'
    return result


class Decoder(Protocol):
    def log_likelihood(self,history:dict,parameters:dict)->float: ...


class ExactDecoder:
    def __init__(self,scenario):self.scenario=scenario;self.cache={}
    def specification(self,history,parameters):
        if history['return_events']:raise ValueError('Returns need an explicit stock-flow observation model; not silently netted.')
        menus=[]
        for product in history['products']:
            rows=[v for k,v in history['frozen_menus'].items() if k.split('|')[1]==product['product']]
            if not rows or any(v!=rows[0] for v in rows):raise ValueError('This exact backend currently supports stationary regime-menu records only.')
            if 'price_regimes' not in rows[0]:raise ValueError('An explicit price-process configuration is required; paid prices are not price regimes.')
            menus.append(rows[0]['price_regimes'])
        usage=parameters['consumption'];items=tuple(replace(item,usage=float(c)) for item,c in zip(self.scenario.items,usage))
        if len(items)!=len(history['products']):raise ValueError('Consumption/product dimension mismatch.')
        scenario=replace(self.scenario,items=items,shared_order_cost=float(parameters['K']))
        key=(history['menu_sha256'],tuple(usage),float(parameters['K']))
        return scenario,menus,key
    def solution(self,history,parameters):
        scenario,menus,key=self.specification(history,parameters)
        if key not in self.cache:self.cache[key]=solve_reference(scenario,menus)
        return self.cache[key]
    def log_likelihood(self,history,parameters):
        solution=self.solution(history,parameters)
        return observed_log_likelihood(solution,history)


class FrozenNeuralDecoder(ExactDecoder):
    def __init__(self,scenario,config):
        super().__init__(scenario)
        from pathlib import Path
        import torch
        from phase4_runout_product import RunoutProductPolicy
        manifest=json.loads(Path(config['manifest']).read_text())
        if manifest.get('status')!='FROZEN':raise ValueError('Neural inference requires a genuinely frozen Phase4 artifact.')
        checkpoint=Path(config['checkpoint'])
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=manifest['checkpoint_sha256']:raise ValueError('Frozen decoder hash mismatch.')
        if len(scenario.items) not in manifest['validated_products']:raise ValueError('Basket size outside frozen decoder validation.')
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.actor=RunoutProductPolicy(saved['width']);self.actor.load_state_dict(saved['state_dict']);self.actor.eval()
        self.actor.requires_grad_(False)
    def solution(self,history,parameters):
        import torch
        from phase4_complete_world import complete_world,prepare_complete
        from phase4_basket import take_world
        scenario,menus,key=self.specification(history,parameters)
        if key not in self.cache:
            world,_=complete_world(scenario,menus,'cpu');m=prepare_complete(world);pieces=[]
            with torch.no_grad():
                for ids in torch.arange(len(m['stocks'])).split(32):
                    d=self.actor.distribution(take_world(world,torch.zeros(len(ids),dtype=torch.long)),m['stocks'][ids],m['prices'][ids])
                    pieces.append(self.actor.log_prob(d,m['actions'][None].expand(len(ids),-1,-1)))
            logs=torch.cat(pieces).reshape(3,m['s'],-1).double().numpy()
            q=torch.stack([world['quantities'][0,j,m['actions'][:,j]] for j in range(len(scenario.items))],-1).numpy()
            self.cache[key]=dict(inventory=m['inventory'].numpy(),quantities=q,next_indices=m['next'].numpy(),logpolicy=logs)
        return self.cache[key]


def observed_log_likelihood(solution,history):
    q=np.asarray(history['recorded_purchase_quantities'],float);prices=np.asarray(history['price_regimes'],int)
    if prices.shape!=(len(q),):raise ValueError('One explicitly observed price regime per week is required.')
    states=len(solution['inventory']);alpha=np.full(states,-np.log(states));score=0.
    for quantities,regime in zip(q,prices):
        ids=np.flatnonzero((solution['quantities']==quantities).all(-1));following=np.full(states,-np.inf)
        flow=alpha[:,None]+solution['logpolicy'][regime][:,ids]
        np.logaddexp.at(following,solution['next_indices'][:,ids].ravel(),flow.ravel())
        z=np.logaddexp.reduce(following)
        if not np.isfinite(z):return -np.inf
        score+=z;alpha=following-z
    return float(score)


def decoder_from_config(config,scenario):
    if config['backend']=='exact':return ExactDecoder(scenario)
    if config['backend']=='frozen_neural':
        return FrozenNeuralDecoder(scenario,config)
    raise ValueError('Unknown decoder backend.')

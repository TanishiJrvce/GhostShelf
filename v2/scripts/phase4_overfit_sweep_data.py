"""Exact64-state batching for the authorized copy-only sweep.

Ragged target masks preserve the original per-state/per-product mean squared
loss. No menu truncation, new sampling, optimizer, or production modification.
"""
import numpy as np
import torch
from phase4_distillation_mechanics import sample,row_data,geom,PARENT
from phase4_history_batches import collate
from phase4_menu_economics import local_economics
from phase4_single import normalize_context
from phase4_basket import take_world


def prepare():
    states=sample()['states'];rows=[];records=[]
    for meta in states:
        world,target=row_data(meta);geometry=geom(meta)
        stock=torch.as_tensor(target['stock'],dtype=torch.float32)[None]
        records.append(dict(world=world,stocks=stock,prices=torch.tensor([meta['price']]),
            teacher=torch.as_tensor(geometry['exact_logs']).exp()[None],actions=geometry['valid_actions']))
        rows.append((meta,world,target,geometry,stock,torch.tensor([meta['price']])))
    batch=collate(records,[torch.tensor([0]) for _ in records],'cpu')
    size=len(rows);mmax=max(len(r[2]['minimums']) for r in rows)
    pmax=max(len(r[2][f'phi{i}']) for r in rows for i in range(3))
    fields=dict(minima=torch.zeros((size,mmax),dtype=torch.float64),gmask=torch.zeros((size,mmax),dtype=torch.bool),
        gtarget=torch.zeros((size,mmax),dtype=torch.float64),gprob=torch.zeros((size,mmax),dtype=torch.float64),
        pm=torch.zeros((size,3,pmax),dtype=torch.float64),ph=torch.zeros((size,3,pmax),dtype=torch.float64),
        pinverse=torch.zeros((size,3,pmax),dtype=torch.long),pmask=torch.zeros((size,3,pmax),dtype=torch.bool),
        ptarget=torch.zeros((size,3,pmax),dtype=torch.float64),pprob=torch.zeros((size,3,pmax),dtype=torch.float64),
        last_min=torch.zeros(size,dtype=torch.long),free=torch.zeros_like(batch['target']))
    actions=batch['world']['quantities'].shape[-1]
    for b,(_,world,target,geometry,_,_) in enumerate(rows):
        m=len(target['minimums']);fields['minima'][b,:m]=torch.as_tensor(target['minimums'])
        fields['gmask'][b,:m]=True;fields['gtarget'][b,:m]=torch.as_tensor(target['G'])
        fields['gprob'][b,:m]=torch.as_tensor(geometry['exact_m_probability']);fields['last_min'][b]=m-1
        exact=torch.as_tensor(geometry['exact_logs']).exp().numpy()
        for item in range(3):
            values=torch.as_tensor(target[f'phi_values{item}']);p=len(values)
            fields['pm'][b,item,:p]=values[:,0];fields['ph'][b,item,:p]=values[:,1]
            fields['pinverse'][b,item,:p]=torch.searchsorted(fields['minima'][b,:m],values[:,0].contiguous())
            fields['pmask'][b,item,:p]=True;fields['ptarget'][b,item,:p]=torch.as_tensor(target[f'phi{item}'])
            fields['pprob'][b,item,:p]=torch.tensor(np.bincount(np.asarray(geometry['phi_inverse'][item]),weights=exact,minlength=p))
        columns=torch.zeros(len(geometry['valid_actions']),dtype=torch.long)
        for item in range(3):columns=columns*actions+geometry['valid_actions'][:,item]
        fields['free'][b,columns]=torch.as_tensor(geometry['free_logs']).exp()
    if not torch.allclose(fields['pprob'].sum(-1),torch.ones((size,3),dtype=torch.float64),atol=1e-12,rtol=0):
        raise RuntimeError('Exact phi category probability masses do not normalize')
    return dict(batch=batch,fields=fields,rows=rows)


def on_device(data,device):
    return dict(batch={k:({n:v.to(device) for n,v in value.items()} if isinstance(value,dict) else value.to(device)) for k,value in data['batch'].items()},
                fields={k:v.to(device) for k,v in data['fields'].items()},rows=data['rows'])


def predictions(actor,data):
    b=data['batch'];f=data['fields'];w=b['world'];local=local_economics(w,b['stock'],b['price'])
    features=actor.features(w,b['stock'],b['price'],local);size=len(b['stock'])
    context=normalize_context(w['context'].reshape(-1,32)).reshape(size,3,32)
    gate=w['shared'].double()/w['sigma'].double();gate=gate/(1+gate)
    g=actor.coupling(features,f['minima'],gate);phis=[];shifts=[]
    for item in range(3):
        cover=torch.zeros_like(f['ph']);cover[:,item]=f['ph'][:,item]
        raw=actor.phi_selected(features,context,cover,f['pm'][:,item],gate)[:,item]
        groups=f['pinverse'][:,item];mask=f['pmask'][:,item].double()
        count=torch.zeros_like(g).scatter_add(1,groups,mask)
        if bool(((count==0)&f['gmask']).any()):raise RuntimeError('Missing feasible ragged phi category')
        shift=torch.zeros_like(g).scatter_add(1,groups,raw*mask)/count.clamp(min=1)
        phis.append(raw-torch.gather(shift,1,groups));shifts.append(shift)
    g=g+torch.stack(shifts).sum(0)
    g=g-torch.gather(g,1,f['last_min'][:,None])
    return g,torch.stack(phis,1)


def residual_penalty(delta,mode):
    if mode=='mse':return delta.square()
    if mode=='huber10':
        # SAME squared loss below10; linear tails have clipped residual
        # gradient, rather than zero gradient from clamping the value.
        return torch.where(delta.abs()<=10,delta.square(),20*delta.abs()-100)
    raise ValueError(mode)


def potential_loss(actor,data,mode):
    g,p=predictions(actor,data);f=data['fields'];dg=g-f['gtarget'];dp=p-f['ptarget']
    gstate=(residual_penalty(dg,mode)*f['gmask']).sum(-1)/f['gmask'].sum(-1)
    pstate=((residual_penalty(dp,mode)*f['pmask']).sum(-1)/f['pmask'].sum(-1)).mean(-1)
    return .5*(gstate+pstate).mean()


def policy_loss(actor,data,chunk=8):
    b=data['batch'];count=len(b['stock']);value=0.
    for ids in torch.arange(count,device=b['stock'].device).split(chunk):
        d=actor.distribution(take_world(b['world'],ids),b['stock'][ids],b['price'][ids])
        logs=actor.log_prob(d,b['actions'][None].expand(len(ids),-1,-1));target=b['target'][ids]
        if bool(((target>0)&~torch.isfinite(logs)).any()):raise RuntimeError('Policy removes exact teacher support')
        clean=torch.where(torch.isfinite(logs),logs,0)
        term=(target*(target.clamp(min=torch.finfo(target.dtype).tiny).log()-clean)).sum(-1).sum()/count
        term.backward();value+=float(term.detach())
    return value

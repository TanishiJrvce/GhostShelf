"""Native-probability KL, complete telemetry and lossless evaluation archives."""
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from phase4_basket import take_world
from phase4_single import normalize_context
from phase4_distillation_mechanics import group_name

GROUPS=('shared_trunk','conditioning_inputs','G_head','phi_head')


class NumericalFailure(RuntimeError):pass


def norms(actor):
    values=[];names=[]
    for group in GROUPS:
        params=[p for n,p in actor.named_parameters() if group_name(n)==group]
        for label in ('gradient','parameter'):
            vector=torch.cat([(p.grad if label=='gradient' else p).detach().double().flatten() for p in params if label!='gradient' or p.grad is not None])
            values.append(vector.square().sum());names.append(group+'_'+label+'_norm')
    vector=torch.stack(values)
    if not torch.isfinite(vector).all():raise NumericalFailure('Nonfinite gradient/parameter norm')
    result=dict(zip(names,vector.sqrt().cpu().tolist()))
    result['overall_gradient_norm']=sum(result[g+'_gradient_norm']**2 for g in GROUPS)**.5
    result['overall_parameter_norm']=sum(result[g+'_parameter_norm']**2 for g in GROUPS)**.5
    return result


class Diagnostics:
    def __init__(self,actor):
        self.actor=actor;self.handles=[];self.stats={};self.original={}
    def __enter__(self):
        for prefix,module in [('G',self.actor.head),('phi',self.actor.phi)]:
            for name,layer in module.named_modules():
                if isinstance(layer,torch.nn.Tanh):
                    def hook(m,args,out,prefix=prefix):
                        x=out.detach();pre=args[0].detach();row=self.stats.setdefault(prefix,[])
                        row.append(torch.stack(((x.abs()>=.99).sum(),torch.tensor(x.numel(),device=x.device),
                                                torch.isnan(x).sum()+torch.isnan(pre).sum(),torch.isinf(x).sum()+torch.isinf(pre).sum())).double())
                    self.handles.append(layer.register_forward_hook(hook))
        for name,label in [('coupling','G_max_abs'),('phi_grid','phi_max_abs'),('phi_selected','phi_max_abs')]:
            original=getattr(self.actor,name);self.original[name]=original
            def wrapped(*args,_fn=original,_label=label,**kwargs):
                value=_fn(*args,**kwargs);v=value.detach();self.stats.setdefault(_label,[]).append(v.abs().max())
                if not torch.isfinite(v).all():raise NumericalFailure('Nonfinite learned potential')
                return value
            setattr(self.actor,name,wrapped)
        return self
    def result(self):
        out={}
        for name,values in self.stats.items():
            if name.endswith('max_abs'):out[name]=float(torch.stack(values).max())
            else:
                saturated,count,nan,inf=torch.stack(values).sum(0).cpu().tolist()
                out[name]=dict(hidden_saturation=saturated/count,NaN_count=int(nan),inf_count=int(inf),hidden_values=int(count))
                if nan or inf:raise NumericalFailure('NaN/inf in hidden activation or preactivation')
        return out
    def __exit__(self,*args):
        for handle in self.handles:handle.remove()
        for name,fn in self.original.items():setattr(self.actor,name,fn)


def backward(actor,batch):
    count=len(batch['stock']);total=0.;structural=0
    for ids in torch.arange(count,device=batch['stock'].device).split(32):
        d=actor.distribution(take_world(batch['world'],ids),batch['stock'][ids],batch['price'][ids])
        actions=batch['actions'][None].expand(len(ids),-1,-1);logs=actor.log_prob(d,actions);target=batch['target'][ids]
        feasible=torch.ones_like(logs,dtype=torch.bool)
        for item in range(actions.shape[-1]):feasible&=torch.gather(d['local']['feasible'][:,item],1,actions[:,:,item])
        if torch.isnan(logs).any() or (torch.isinf(logs)&feasible).any():raise NumericalFailure('NaN/inf on feasible basket log probability')
        structural+=int((~feasible&torch.isneginf(logs)).sum())
        clean=torch.where(torch.isfinite(logs),logs,0)
        loss=(target*(target.clamp(min=torch.finfo(target.dtype).tiny).log()-clean)).sum()/count
        if not torch.isfinite(loss):raise NumericalFailure('Nonfinite exact-policy KL')
        loss.backward();total+=float(loss.detach())
    return total,structural


def step(actor,opt,store,choices,reference=False,diagnostics=False):
    start=time.perf_counter();batches={};timing=dict(cpu_selection_seconds=0.,transfer_seconds=0.,assembly_seconds=0.)
    for j in (2,3):
        batches[j],detail=store.batch(choices[j],reference)
        for k,v in detail.items():timing[k]+=v
    actor.zero_grad();forward=time.perf_counter();losses={};structural=0;diag=None
    context=Diagnostics(actor) if diagnostics else None
    if context:context.__enter__()
    try:
        for j in (2,3):losses[str(j)],invalid=backward(actor,batches[j]);structural+=invalid
        for p in actor.parameters():
            if p.grad is not None:p.grad.mul_(.5)
        if context:diag=context.result()
    finally:
        if context:context.__exit__(None,None,None)
    torch.cuda.synchronize() if next(actor.parameters()).is_cuda else None
    timing['forward_backward_seconds']=time.perf_counter()-forward;monitor=time.perf_counter();metrics=norms(actor)
    timing['norm_logging_seconds']=time.perf_counter()-monitor;tick=time.perf_counter();opt.step()
    torch.cuda.synchronize() if next(actor.parameters()).is_cuda else None
    timing['optimizer_seconds']=time.perf_counter()-tick;timing['total_seconds']=time.perf_counter()-start
    if any(not torch.isfinite(p).all() for p in actor.parameters()):raise NumericalFailure('Nonfinite updated parameter')
    return dict(loss=(losses['2']+losses['3'])/2,loss_per_basket_size=losses,norms_pre_update=metrics,
                timing=timing,diagnostics=diag,structural_masked_minus_inf=structural,NaN_count=0,inf_count=0)


def compressed(path,arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);pending=path.with_suffix('.pending')
    with pending.open('wb') as stream:np.savez_compressed(stream,**arrays);stream.flush();os.fsync(stream.fileno())
    pending.replace(path)


@torch.no_grad()
def evaluate(actor,store,folder,label,progress=None):
    from prepare_phase4_generalisation import dump
    folder=Path(folder)/label;rows=[];start=time.perf_counter();actor.eval()
    for wi,row in enumerate(store.rows):
        path=folder/f"{row['role']}_{row['products']}_{row['seed']}.json"
        if path.exists():
            saved=json.loads(path.read_text())
            if saved['label']!=label:raise RuntimeError('Evaluation label mismatch')
            rows.append(saved);continue
        samples=[]
        for ci,r in enumerate(store.gpu[wi]):
            archive=folder/'states'/f"{row['role']}_{row['products']}_{row['seed']}_{ci:02d}.npz"
            if archive.exists():
                with np.load(archive,allow_pickle=False) as z:samples.extend(json.loads(str(z['rows_json'])))
                continue
            b=store.eval_batch(wi,ci);arrays={k:[] for k in ['network_prob','exact_prob','feasible','G','phi','thresholds','cover','own_feasible']};entries=[]
            for ids in torch.arange(64,device=store.device).split(32):
                d=actor.distribution(take_world(b['world'],ids),b['stock'][ids],b['price'][ids]);actions=b['actions'][None].expand(len(ids),-1,-1)
                logs=actor.log_prob(d,actions);exact=b['target'][ids];prob=logs.exp();feasible=torch.ones_like(logs,dtype=torch.bool)
                for item in range(row['products']):feasible&=torch.gather(d['local']['feasible'][:,item],1,actions[:,:,item])
                if torch.isnan(prob).any() or torch.isinf(prob).any():raise NumericalFailure('Nonfinite evaluation probability')
                tv=(prob-exact).abs().sum(-1)/2;normalized=(logs.softmax(-1)-exact).abs().sum(-1)/2
                minimums=d['cover'].reshape(len(ids),-1)
                G=actor.coupling(d['features'],minimums,d['gate']);phi=actor.phi_grid(d['features'],d['context'],d['cover'],minimums,d['gate'])
                values=dict(network_prob=prob,exact_prob=exact,feasible=feasible,G=G,phi=phi,thresholds=minimums,cover=d['cover'],own_feasible=d['local']['feasible'])
                for key,value in values.items():arrays[key].append(value.cpu().numpy())
                for local,index in enumerate(ids.cpu().tolist()):
                    original=int(r['original_ids'][index]);k=float(b['world']['shared'][index]);binname='0' if k==0 else '(0,1]' if k<=1 else '(1,2]' if k<=2 else '(2,4]'
                    entries.append(dict(candidate=ci,sample=index,original_flat_state=original,measure='uniform' if index<32 else 'occupancy',
                                        K=k,K_bin=binname,tied=bool(r['sample']['tied'][original]),TV=float(tv[local]),
                                        normalized_TV_diagnostic=float(normalized[local]),native_mass_error=float(abs(prob[local].sum()-1))))
            arrays={k:np.concatenate(v) for k,v in arrays.items()};arrays.update(stock=b['stock'].cpu().numpy(),price=b['price'].cpu().numpy(),actions=b['actions'].cpu().numpy(),rows_json=np.array(json.dumps(entries)))
            compressed(archive,arrays);samples.extend(entries)
        saved=dict(label=label,seed=row['seed'],products=row['products'],role=row['role'],rows=samples,metrics={})
        for measure in ('uniform','occupancy'):
            relevant=[x for x in samples if x['measure']==measure]
            saved['metrics'][measure]=dict(mean_TV=float(np.mean([x['TV'] for x in relevant])),
                 K_bins={key:float(np.mean([x['TV'] for x in relevant if x['K_bin']==key])) if any(x['K_bin']==key for x in relevant) else None for key in ['0','(0,1]','(1,2]','(2,4]']},
                 ties={key:float(np.mean([x['TV'] for x in relevant if x['tied']==flag])) if any(x['tied']==flag for x in relevant) else None for key,flag in [('tied',True),('untied',False)]})
        dump(path,saved);rows.append(saved)
        if progress:dump(progress,dict(status='EVALUATING',label=label,worlds_done=len(rows),worlds_total=len(store.rows)))
    groups={}
    for row in rows:
        group=('historical8_seen_by_step400_trunk' if row['role'].startswith('historical') else row['role']+'_J'+str(row['products']))
        groups.setdefault(group,[]).append(row)
    report=dict(label=label,seconds=time.perf_counter()-start,worlds=len(rows),groups={},primary_TV='Native decoder probabilities, no renormalization; normalized TV retained as diagnostic',state_archives='Lossless compressed arrays of exact/native network basket probabilities, feasibility masks,G,phi,cover,thresholds and sample identity')
    for group,worlds in groups.items():
        report['groups'][group]={}
        for measure in ('uniform','occupancy'):
            values=[w['metrics'][measure]['mean_TV'] for w in worlds];flat=[x for w in worlds for x in w['rows'] if x['measure']==measure]
            report['groups'][group][measure]=dict(mean_TV=float(np.mean(values)),world_P90=float(np.quantile(values,.9)),world_max=float(max(values)),per_world={str(w['seed']):w['metrics'][measure] for w in worlds},
                 K_bins={k:float(np.mean([x['TV'] for x in flat if x['K_bin']==k])) if any(x['K_bin']==k for x in flat) else None for k in ['0','(0,1]','(1,2]','(2,4]']},
                 ties={name:float(np.mean([x['TV'] for x in flat if x['tied']==flag])) if any(x['tied']==flag for x in flat) else None for name,flag in [('tied',True),('untied',False)]})
    dump(folder/'summary.json',report);actor.train();return report


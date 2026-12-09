"""A2 fixed matched-state CPU probes: loss-wise gradients and cosine conflicts."""
import json,time,argparse,hashlib
from pathlib import Path
import numpy as np
import torch
import phase4_runtime as rt
from priority_A_seen import snapshots,actor_at
from phase4_history_batches import collate,log_probabilities
from phase4_basket import take_world
from phase4_window_history import window_loss
from phase4_stream_pool import draw
from phase4_runout_monotone import table
from phase4_trip_response import discounted_trip_rate

OUT=rt.OUT.parent/'priority_diagnostics'
def vector(actor):return torch.cat([p.grad.detach().double().flatten() if p.grad is not None else torch.zeros(p.numel(),dtype=torch.float64) for p in actor.parameters()])
def norms(actor,v):
    offset=0;parts={'G':[],'phi':[],'shared':[]}
    for name,p in actor.named_parameters():
        key='G' if name.startswith('head.') else 'phi' if name.startswith('phi.') else 'shared'
        parts[key].append(v[offset:offset+p.numel()]);offset+=p.numel()
    return {k:float(torch.cat(x).norm()) for k,x in parts.items()}|dict(all=float(v.norm()))
def cosine(a,b):return float(a@b/(a.norm()*b.norm())) if float(a.norm()*b.norm()) else None
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint');ap.add_argument('--output');args=ap.parse_args()
    torch.set_num_threads(1);start=time.perf_counter();OUT.mkdir(exist_ok=True,parents=True)
    metadata=json.loads((rt.OUT/'history_training/stream_cpu_32.json').read_text());data=torch.load(rt.ROOT/metadata['cache'],weights_only=True,map_location='cpu');rows=[]
    chosen=snapshots() if not args.checkpoint else [(int(Path(args.checkpoint).stem.split('_')[-1]),Path(args.checkpoint))]
    destination=Path(args.output) if args.output else OUT/'A2_gradients.json';destination.parent.mkdir(parents=True,exist_ok=True)
    for step,path in chosen:
        actor=actor_at(path)
        for j in (2,3):
            pair=next(p for p in data['pool'][j] if p['mode']=='K_plus_0.5')['records'];rng=np.random.default_rng(8800631+j)
            sampling=torch.stack([r['occupancy'] for r in pair]).mean(0);ids=torch.tensor(rng.choice(len(sampling),32,p=sampling.numpy()))
            batch=collate(pair,[ids,ids],'cpu');logs=log_probabilities(actor,batch,32);target=batch['target'];clean=torch.where(torch.isfinite(logs),logs,0)
            importance=torch.cat([r['occupancy'][ids]/sampling[ids] for r in pair]);kl=((target*(target.clamp(min=torch.finfo(target.dtype).tiny).log()-clean)).sum(-1)*importance).mean()
            p=target.reshape(2,32,-1);q=logs.reshape(2,32,-1);mass=p.sum(0);truth=p/mass[None].clamp(min=torch.finfo(p.dtype).tiny)
            possible=torch.isfinite(q).any(0,keepdim=True);safe=torch.where(possible,q,0);predicted=safe-torch.logsumexp(safe,0,keepdim=True);predicted=torch.where(torch.isfinite(predicted),predicted,0)
            matched=(mass*.5*(truth*(truth.clamp(min=torch.finfo(p.dtype).tiny).log()-predicted)).sum(0)).sum(-1).mean()
            vectors={};values={}
            for name,loss in (('policy',kl),('matched',matched)):
                actor.zero_grad();loss.backward(retain_graph=True);vectors[name]=vector(actor);values[name]=float(loss.detach())
            del logs,kl,matched,batch
            actor.zero_grad();groups=draw(np.random.default_rng(8900631+j),2 if j==3 else 1,j);losses=[]
            for g in groups:
                _,h=window_loss(actor,g,'cpu',True,32,weight=1/len(groups));losses.append(h['history_loss'])
            vectors['history']=vector(actor);values['history']=float(np.mean(losses))
            actor.zero_grad();leaves=[];rates=[]
            for r in pair:
                with torch.no_grad():leaf=table(actor,r,'cpu',32).detach()
                leaf.requires_grad_();leaves.append(leaf);rates.append(discounted_trip_rate(leaf.reshape_as(r['teacher_logs']),r))
            penalty=torch.relu(rates[1]-rates[0]).square();penalty.backward()
            for r,leaf in zip(pair,leaves):table(actor,r,'cpu',32,leaf.grad)
            vectors['monotonicity']=vector(actor);values['monotonicity']=float(penalty.detach())
            policy=(vectors['policy']+vectors['matched'])/2;weight=2 if j==3 else 1
            row=dict(checkpoint=step,products=j,loss_values=values,norms={k:norms(actor,v) for k,v in vectors.items()},
                checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                history_over_policy=float(vectors['history'].norm()/policy.norm()),weighted_history_over_policy=float(weight*vectors['history'].norm()/policy.norm()),
                history_policy_cosine=cosine(vectors['history'],policy),history_matched_cosine=cosine(vectors['history'],vectors['matched']),
                scope='Two fixed matched policy worlds x32 identical states, fixed cached history worlds, pre-clipping CPU gradients; not complete production batch/population gradient statistics')
            for group in ('G','phi'):
                row['history_policy_ratio_'+group]=row['norms']['history'][group]/row['norms']['policy'][group] if row['norms']['policy'][group] else None
            rows.append(row);destination.write_text(json.dumps(dict(rows=rows,seconds=time.perf_counter()-start),indent=2));print(json.dumps(row),flush=True)
if __name__=='__main__':main()

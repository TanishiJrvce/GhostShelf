"""Penalize increases in normalized discounted trip frequency for matched K."""
import torch
from phase4_basket import take_world
from phase4_trip_response import discounted_trip_rate

def table(actor,record,device,chunk,gradient=None):
    pieces=[];n=len(record['stocks']);world={k:v.to(device) for k,v in record['world'].items()}
    for ids in torch.arange(n,device=device).split(chunk):
        w=take_world(world,torch.zeros(len(ids),device=device,dtype=torch.long))
        d=actor.distribution(w,record['stocks'][ids.cpu()].to(device),record['prices'][ids.cpu()].to(device))
        logs=actor.log_prob(d,record['actions'].to(device)[None].expand(len(ids),-1,-1))
        if gradient is None:pieces.append(logs)
        else:torch.autograd.backward(torch.where(torch.isfinite(logs),logs,0),gradient[ids])
    if gradient is None:return torch.cat(pieces)

def monotone_loss(actor,pool,rng,device,chunk=32):
    leaves=[];records=[];penalties=[];violations=[]
    for j in (2,3):
        pairs=[p for p in pool[j] if p['mode']=='K_plus_0.5']
        pair=pairs[int(rng.integers(len(pairs)))]['records'];rates=[]
        for record in pair:
            with torch.no_grad():logs=table(actor,record,device,chunk).detach()
            logs.requires_grad_();leaves.append(logs);records.append(record)
            rates.append(discounted_trip_rate(logs.reshape_as(record['teacher_logs'].to(device)),record))
        difference=rates[1]-rates[0]
        penalties.append(torch.relu(difference).square());violations.append(float(torch.relu(difference).detach()))
    loss=torch.stack(penalties).mean()
    loss.backward()
    for leaf,record in zip(leaves,records):table(actor,record,device,chunk,leaf.grad)
    return dict(loss=float(loss.detach()),positive_trip_response=violations,scope='Sampled matched-K discounted-trip penalty; not a global monotonicity guarantee')

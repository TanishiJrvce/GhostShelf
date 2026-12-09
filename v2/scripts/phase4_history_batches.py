"""Float64 small-basket policy batches without losing local menu identities."""
import torch
from torch.nn.functional import pad
from phase4_basket import take_world


def collate(records,selections,device):
    if not records or len(records)!=len(selections):raise ValueError('Supply each world and its selected states.')
    j=records[0]['world']['money'].shape[1]
    if any(r['world']['money'].shape[1]!=j for r in records):raise ValueError('Batch by product count.')
    keys=set(records[0]['world'])
    if any(set(r['world'])!=keys for r in records):raise ValueError('Do not mix different menu input contracts.')
    actions=max(r['world']['quantities'].shape[-1] for r in records)
    grid=max(r['world']['base_values'].shape[-1] for r in records)
    worlds={k:[] for k in keys};stocks=[];prices=[];targets=[]
    for record,ids in zip(records,selections):
        n=len(ids);missing=actions-record['world']['quantities'].shape[-1]
        for key,value in record['world'].items():
            value=value.to(device)
            if key in ('base_values','base_trips'):value=pad(value,(0,grid-value.shape[-1]))
            elif key in ('quantities','action_valid','cash','action_valid_by_regime'):value=pad(value,(0,missing))
            elif key=='pack_counts':value=pad(value,(0,0,0,missing))
            worlds[key].append(value.expand(n,*value.shape[1:]))
        stocks.append(record['stocks'][ids.to(record['stocks'].device)].to(device))
        prices.append(record['prices'][ids.to(record['prices'].device)].to(device))
        local_actions=record['actions'].to(device)
        columns=torch.zeros(len(local_actions),dtype=torch.long,device=device)
        for i in range(j):columns=columns*actions+local_actions[:,i]
        target=torch.zeros((n,actions**j),dtype=torch.float64,device=device)
        source=record['teacher'].reshape(len(record['stocks']),-1)
        target[:,columns]=source[ids.to(source.device)].to(device).double();targets.append(target)
    return dict(world={k:torch.cat(v).to(device) for k,v in worlds.items()},stock=torch.cat(stocks).to(device),
        price=torch.cat(prices).to(device),target=torch.cat(targets).to(device),
        actions=torch.cartesian_prod(*(torch.arange(actions,device=device) for _ in range(j))).reshape(-1,j))


def log_probabilities(actor,batch,chunk=128):
    pieces=[]
    for ids in torch.arange(len(batch['stock']),device=batch['stock'].device).split(chunk):
        d=actor.distribution(take_world(batch['world'],ids),batch['stock'][ids],batch['price'][ids])
        pieces.append(actor.log_prob(d,batch['actions'][None].expand(len(ids),-1,-1)))
    return torch.cat(pieces)

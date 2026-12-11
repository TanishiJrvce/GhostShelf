"""Exact, read-only GPU residency and reproducible hierarchical sampling."""
import json
import time
from collections import OrderedDict
import numpy as np
import torch
from prepare_phase4_generalisation import OUT
from phase4_history_batches import collate


class Resident:
    def __init__(self,device='cuda',cpu_fixture=False):
        self.device=device;self.spec=json.loads((OUT/'inventory.json').read_text())
        self.rows=self.spec['training']+self.spec['fresh']+self.spec['historical'];self.cpu=[];self.gpu=[]
        if cpu_fixture:
            self.rows=[]
            for j in (2,3):
                eligible=[r for r in self.spec['training'] if r['products']==j]
                self.rows.extend((eligible[0],eligible[-1]))
        self.training={j:[] for j in (2,3)};self.offsets=[];self.cells=0;self.candidates=0
        sizes={};descriptions=[];start=time.perf_counter()
        for wi,row in enumerate(self.rows):
            path=OUT/'policies'/f"{row['role']}_{row['products']}_{row['seed']}.pt"
            g=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
            if cpu_fixture:g=dict(g,records=[g['records'][4]],samples=[g['samples'][4]])
            self.cpu.append(g)
            if row['role']=='training':self.training[row['products']].append(wi)
            items=[];offset=[]
            for ci,r in enumerate(g['records']):
                train=row['role']=='training';sample=g['samples'][ci];ids=torch.tensor(sample['indices']['uniform']+sample['indices']['occupancy'])
                item=dict(world={},sample=sample,original_ids=ids,seed=row['seed'],candidate=ci,role=row['role'],products=row['products'])
                if train:
                    cdf=np.cumsum(r['occupancy'].numpy());cdf/=cdf[-1];item['sampling_cdf']=cdf
                if train:
                    offset.append((self.cells,self.candidates));self.cells+=len(r['stocks']);self.candidates+=1
                else:offset.append(None)
                values={k:r[k] if train or k=='actions' else r[k][ids] for k in ('stocks','prices','actions','occupancy')}
                values['teacher']=r['teacher'].reshape(len(r['stocks']),-1) if train else r['teacher'].reshape(len(r['stocks']),-1)[ids]
                for key,value in values.items():
                    value=value.contiguous();dt=value.dtype;n=value.numel();base=sizes.get(dt,0);sizes[dt]=base+n
                    descriptions.append((item,key,dt,base,tuple(value.shape),value))
                for key,value in r['world'].items():
                    value=value.contiguous();dt=value.dtype;n=value.numel();base=sizes.get(dt,0);sizes[dt]=base+n
                    descriptions.append((item['world'],key,dt,base,tuple(value.shape),value))
                items.append(item)
            self.offsets.append(offset);self.gpu.append(items)
        self.payload_bytes=sum(n*torch.empty((),dtype=dt).element_size() for dt,n in sizes.items())
        self.buffers={dt:torch.empty(n,dtype=dt,device=device) for dt,n in sizes.items()}
        for target,key,dt,base,shape,value in descriptions:
            view=self.buffers[dt][base:base+value.numel()].reshape(shape);view.copy_(value);target[key]=view
        del descriptions
        if device=='cuda':torch.cuda.synchronize()
        self.preload_seconds=time.perf_counter()-start
        self.state_counts=np.zeros(self.cells,dtype=np.uint32);self.candidate_counts=np.zeros(self.candidates,dtype=np.uint32)
        self.world_counts=np.zeros(len(self.rows),dtype=np.uint32)

    def draw(self,rng,worlds=16,states=32,reference_sampler=False):
        choices={}
        for j in (2,3):
            selected=rng.choice(self.training[j],worlds,replace=False);choices[j]=[]
            for wi in selected:
                wi=int(wi);ci=int(rng.integers(len(self.cpu[wi]['records'])));r=self.cpu[wi]['records'][ci]
                ids=np.asarray(rng.choice(len(r['stocks']),states,p=r['occupancy'].numpy()) if reference_sampler else
                               np.searchsorted(self.gpu[wi][ci]['sampling_cdf'],rng.random(states),side='right'),dtype=np.int64)
                choices[j].append((wi,ci,ids))
        return choices

    def count(self,choices):
        for entries in choices.values():
            for wi,ci,ids in entries:
                offset,candidate=self.offsets[wi][ci];np.add.at(self.state_counts,offset+ids,1)
                self.candidate_counts[candidate]+=len(ids);self.world_counts[wi]+=1

    def batch(self,entries,reference=False):
        start=time.perf_counter()
        if reference:
            records=[]
            # Preselect on CPU, then explicitly time CPU->GPU copies. This is
            # algebraically the original collate path; CPU check proves equality.
            for wi,ci,ids in entries:
                r=self.cpu[wi]['records'][ci];q=torch.as_tensor(ids)
                records.append(dict(world=r['world'],stocks=r['stocks'][q],prices=r['prices'][q],
                                    teacher=r['teacher'].reshape(len(r['stocks']),-1)[q],actions=r['actions']))
            cpu_seconds=time.perf_counter()-start;transfer=time.perf_counter()
            records=[{k:({n:v.to(self.device) for n,v in value.items()} if isinstance(value,dict) else value.to(self.device)) for k,value in r.items()} for r in records]
            selected=[torch.arange(len(r['stocks']),device=self.device) for r in records]
        else:
            cpu_seconds=time.perf_counter()-start;transfer=time.perf_counter()
            matrix=torch.as_tensor(np.stack([ids for _,_,ids in entries])).to(self.device)
            records=[self.gpu[wi][ci] for wi,ci,_ in entries];selected=list(matrix)
        if self.device=='cuda':torch.cuda.synchronize()
        transfer_seconds=time.perf_counter()-transfer;assembly=time.perf_counter()
        # Resident metadata fields are reporting only, never world inputs.
        records=[{k:r[k] for k in ('world','stocks','prices','teacher','actions')} for r in records]
        b=collate(records,selected,self.device)
        if self.device=='cuda':torch.cuda.synchronize()
        return b,dict(cpu_selection_seconds=cpu_seconds,transfer_seconds=transfer_seconds,assembly_seconds=time.perf_counter()-assembly)

    def eval_batch(self,wi,ci):
        r=self.gpu[wi][ci]
        ids=r['original_ids'].to(self.device) if r['role']=='training' else torch.arange(64,device=self.device)
        return collate([{k:r[k] for k in ('world','stocks','prices','teacher','actions')}],[ids],self.device)

    def coverage(self):
        result={}
        for j in (2,3):
            total=hit=0
            for wi in self.training[j]:
                for ci,r in enumerate(self.cpu[wi]['records']):
                    offset,_=self.offsets[wi][ci];n=len(r['stocks']);total+=n;hit+=int(np.count_nonzero(self.state_counts[offset:offset+n]))
            result[str(j)]=dict(total=total,distinct=hit,fraction=hit/total)
        result['all']=dict(total=self.cells,distinct=int(np.count_nonzero(self.state_counts)),fraction=float(np.count_nonzero(self.state_counts)/self.cells))
        return result


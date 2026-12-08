"""Fresh exact-control shards with 25% matched-world slots per update.

Training and checkpoint selection have independent declared seeds. Final V1
seeds are recorded but not generated/read here. Disk shards bound CPU memory.
Every fresh pair shares physical action identities and current-state support.
"""
import argparse
import hashlib
import json
import time
from dataclasses import replace,asdict
import phase4_runtime as rt
import numpy as np
import torch
from phase4_worlds import scenarios
from phase4_value_worlds import value_world
from phase4_joint import prepare
from phase4_joint_value import soft_policy_from_table
from phase4_train_joint_value import control_target
from phase4_runout_actor import RunoutPolicy
from phase4_runout_menus import replace_menus,prepare_complete
from phase4_io import save_torch
from train_phase4_runout import assess
from phase4_runout_batch import update
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'runout_actor/stream';DATA=rt.DATA/'runout_actor/stream'


def hashes():
    return {n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in
        ('stream_phase4_runout.py','phase4_runout_actor.py','phase4_runout_menus.py','train_phase4_runout.py','phase4_menu_economics.py','phase4_runout_batch.py')}


def full_menus(s):
    result=[]
    for it in s.items:
        menus=[]
        for p in it.prices:
            if it.schedule=='pack':m=dict(model='pack',packs=[dict(quantity=1,cost=p),dict(quantity=2,cost=1.7*p),dict(quantity=3,cost=2.1*p)])
            elif it.schedule in ('all_units','incremental'):m=dict(model=it.schedule,base_price=p,breaks=[1.,float(min(3,it.capacity))],discounts=[.08*p,.18*p])
            else:m=dict(model='flat',base_price=p,breaks=[],discounts=[])
            menus.append(m)
        result.append(menus)
    return result


@torch.no_grad()
def record(s,device,complete=False):
    w=value_world([s],device,baseline='surrogate');menus=full_menus(s) if complete else None
    if menus is not None:w,compiled=replace_menus(w,menus)
    m=prepare_complete(w) if complete else prepare(w)
    value,n=control_target(m);p,logs,_=soft_policy_from_table(m,value)
    return dict(world={k:v.cpu() for k,v in w.items()},stocks=m['stocks'].cpu(),prices=m['prices'].cpu(),
        actions=m['actions'].cpu(),teacher=p.reshape(-1,m['a']).float().cpu(),log_teacher=logs.reshape(-1,m['a']).cpu(),
        products=len(s.items),scenario_json=json.dumps(asdict(s)),menus_json=json.dumps(menus),planner_iterations=n)


def specs(j,block):
    rng=np.random.default_rng(850901+1000*j+block)
    settings=scenarios(16,j,750901+1000*j+block,small=True);result=[];pairs=[]
    for i,s in enumerate(settings[:12]):result.append((s,i%4==3))
    for which,s in enumerate(settings[12:14]):
        if which==0:
            s=replace(s,shared_order_cost=float(rng.uniform(0,3.5)));child=replace(s,shared_order_cost=s.shared_order_cost+.5)
        else:
            options=np.arange(.5,s.items[0].capacity/2-.49,.5)
            if not len(options):raise RuntimeError('No within-domain consumption pair available.')
            it=replace(s.items[0],usage=float(rng.choice(options)));s=replace(s,items=(it,)+s.items[1:])
            child=replace(s,items=(replace(it,usage=it.usage+.5),)+s.items[1:])
        pairs.append((len(result),len(result)+1));result.extend(((s,True),(child,True)))
    return result,pairs


def batch_generate(block,device,folder):
    folder.mkdir(parents=True,exist_ok=True);entries=[];pairs=[];records=[]
    for j in (2,3):
        settings,match=specs(j,block);offset=len(entries)
        for i,(s,complete) in enumerate(settings):
            path=folder/f'{j}_{i}.pt';r=record(s,device,complete);save_torch(path,r)
            entries.append(str(path.relative_to(DATA)));records.append(r)
        pairs.extend((a+offset,b+offset) for a,b in match)
    for a,b in pairs:
        if not torch.equal(records[a]['actions'],records[b]['actions']) or not torch.equal(records[a]['stocks'],records[b]['stocks']):raise RuntimeError('Matched worlds do not share physical choice/state identities.')
    return dict(entries=entries,pairs=pairs),records


def sample_pool(shards,rng):
    # 12 independent worlds + two matched pairs per product count.
    rows=[];pairs=[]
    for j in (2,3):
        chosen=rng.choice(len(shards)*2,2,replace=False);pair_keys=[];used=set()
        for key in chosen:
            si=int(key)//2;pi=(0 if j==2 else 2)+int(key)%2;pair=shards[si]['pairs'][pi]
            pair_keys.append((si,pair));used.update(si*16+i%16 for i in pair)
        available=[i for i in range(len(shards)*16) if i not in used]
        for key in rng.choice(available,12,replace=False):
            si=int(key)//16;index=(0 if j==2 else 16)+int(key)%16
            rows.append(torch.load(DATA/shards[si]['entries'][index],weights_only=True,map_location='cpu'))
        for si,pair in pair_keys:
            shard=shards[si]
            offset=len(rows);rows.extend(torch.load(DATA/shard['entries'][i],weights_only=True,map_location='cpu') for i in pair);pairs.append((offset,offset+1))
    return rows,pairs


def selection(device):
    result=[]
    for j in (2,3):
        for i,s in enumerate(scenarios(32,j,950901+j,small=True)):
            path=DATA/'selection'/f'{j}_{i}.pt'
            if path.exists():r=torch.load(path,weights_only=True,map_location='cpu')
            else:r=record(s,device,i%4==3);save_torch(path,r)
            result.append(r)
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=('dry','probe','train'),default='dry')
    ap.add_argument('--shards',type=int,default=125);ap.add_argument('--updates-per-shard',type=int,default=32);args=ap.parse_args()
    torch.set_num_threads(1);torch.manual_seed(550901);OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    manifest=dict(status='RUNNING',source=hashes(),stage=args.stage,selection_seeds={str(j):950901+j for j in (2,3)},
        final_seeds={str(j):1050901+j for j in (2,3)},final_worlds_generated=False,worlds_per_update=32,matched_world_fraction=.25,
        matched_loss_lambda=1.,target_worlds_per_size=args.shards*16)
    rt.dump(OUT/(args.stage+'_manifest.json'),manifest)
    try:
        rng=np.random.default_rng(550901)
        if args.stage=='dry':
            shard,_=batch_generate(0,'cpu',DATA/'cpu_dry');records,pairs=sample_pool([shard],rng)
            if len({r['scenario_json']+r['menus_json'] for r in records})!=32:raise RuntimeError('CPU batch contains duplicate worlds.')
            actor=RunoutPolicy(64);opt=torch.optim.Adam(actor.parameters(),lr=.001)
            loss,pair,norm=update(actor,records,opt,rng,'cpu',states=16,matched=pairs)
            manifest.update(policy_kl=loss,pair_loss=pair,gradient_norm=norm,complete_menu_worlds=sum('cash' in r['world'] for r in records))
        else:
            dry=json.loads((OUT/'dry_manifest.json').read_text())
            if dry['status']!='PASS' or dry['source']!=hashes():raise RuntimeError('Run the current 32-world matched/full-menu CPU path first.')
            torch.cuda.reset_peak_memory_stats();actor=RunoutPolicy(64).cuda()
            saved=torch.load(rt.OUT/'runout_actor/fit8_best.pt',weights_only=True,map_location='cuda');actor.load_state_dict(saved['state_dict'])
            opt=torch.optim.Adam(actor.parameters(),lr=.0005)
            if args.stage=='probe':
                _,records=batch_generate(1,'cuda',DATA/'gpu_probe')
                _,pairs=specs(2,1);pairs=pairs+[(a+16,b+16) for a,b in pairs]
                values=update(actor,records,opt,rng,'cuda',states=64,matched=pairs);torch.cuda.synchronize();manifest['update']=values
            else:
                probe=json.loads((OUT/'probe_manifest.json').read_text())
                if probe['status']!='PASS' or probe['source']!=hashes():raise RuntimeError('Run the measured GPU path first.')
                valid=selection('cuda');shards=[];history=[];best=float('inf');step=0;first_block=0
                if (OUT/'latest.pt').exists():
                    prior=torch.load(OUT/'latest.pt',weights_only=True,map_location='cuda')
                    if prior['source']!=hashes():raise RuntimeError('Preserve the previous stream before changing its source.')
                    actor.load_state_dict(prior['state_dict']);opt.load_state_dict(prior['optimizer']);rng.bit_generator.state=prior['rng_state']
                    shards=prior['shards'];first_block=prior['block']+1;step=prior['step']
                    history=json.loads((OUT/'history.json').read_text())[:first_block];best=min(r['selection']['worst_tv'] for r in history)
                for block in range(first_block,args.shards):
                    shard,_=batch_generate(block+100,'cuda',DATA/'pool'/str(block));shards.append(shard)
                    rt.dump(DATA/'pool/manifest.json',dict(status='GROWING',source=hashes(),shards=shards,worlds_per_size=16*len(shards)))
                    for _ in range(args.updates_per_shard):
                        records,pairs=sample_pool(shards,rng);loss,pair,norm=update(actor,records,opt,rng,'cuda',matched=pairs);step+=1
                    score=assess(actor,valid,'cuda');row=dict(block=block,step=step,kl=loss,pair_loss=pair,selection=score,worlds_per_size=len(shards)*16,seconds=time.perf_counter()-start)
                    history.append(row);rt.dump(OUT/'history.json',history)
                    checkpoint=dict(state_dict=actor.state_dict(),width=64,version=actor.version,step=step,optimizer=opt.state_dict(),source=hashes(),rng_state=rng.bit_generator.state,block=block,shards=shards)
                    save_torch(OUT/'latest.pt',checkpoint)
                    if score['worst_tv']<best:best=score['worst_tv'];save_torch(OUT/'best.pt',checkpoint)
                    print(json.dumps({k:v for k,v in row.items() if k!='selection'}|dict(selection_mean_tv=score['mean_tv'],selection_worst_tv=score['worst_tv'])),flush=True)
                rt.dump(DATA/'pool/manifest.json',dict(status='COMPLETE',source=hashes(),shards=shards,worlds_per_size=16*len(shards)))
            manifest['peak_gpu_mb']=torch.cuda.max_memory_allocated()/1024**2
        manifest.update(status='PASS',seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb())
    except BaseException as e:manifest.update(status='FAILED',error=str(e));raise
    finally:rt.dump(OUT/(args.stage+'_manifest.json'),manifest)


if __name__=='__main__':main()

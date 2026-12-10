"""CPU-only identical-product recovery, explicitly KNOWN INITIAL STOCK.

Snapshots are fixed before evaluation. No hidden-stock filtering approximation
is used: stock paths are deterministic given recorded initial stock and orders.
"""
import argparse,hashlib,json,math,os,sys,time
from dataclasses import replace,asdict
import numpy as np
import csv
import phase4_runtime as rt
from phase4_exact import item_actions
from phase4_symmetric_exact import solve
from phase4_symmetric_histories import simulate,exact_likelihood,representative_actions
from validate_phase4_symmetric_exact import scenario
OUT=rt.OUT/'symmetric_known_stock_fast';GRID=np.arange(0,4.01,.5)

def ready(name):
 if name=='original':
  folder=rt.OUT/'posterior_kl_history'
  return (folder/'selection/step_000400.json').exists() and json.loads((folder/'train_manifest.json').read_text()).get('status')=='COMPLETE'
 return (rt.OUT/'posterior_kl_second_runout/selection/step_000300.json').exists()

def cached_solve(s):
 source=hashlib.sha256((rt.ROOT/'scripts/phase4_symmetric_exact.py').read_bytes()).hexdigest()
 key=hashlib.sha256(json.dumps(dict(scenario=asdict(s),solver=source),sort_keys=True).encode()).hexdigest()
 path=rt.DATA/'symmetric_known_stock_exact'/f'{key}.npz';path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():
  with np.load(path,allow_pickle=False) as stored:m={k:stored[k] for k in stored.files}
 else:
  solved=solve(s,store_keys=False)
  m={k:solved[k] for k in ('starts','mass','logmass','logmult')};m['states']=np.array(solved['states'],dtype=np.int32)
  temporary=path.with_suffix('.pending.npz');np.savez_compressed(temporary,**m);os.replace(temporary,path)
 m['states']=[tuple(x) for x in m['states']];m['lookup']={counts:i for i,counts in enumerate(m['states'])};m['scenario']=s
 return m

def summarize():
 grouped={}
 for path in (OUT/'worlds').glob('*.json'):
  r=json.loads(path.read_text());grouped.setdefault((r['capacity'],r['menu'],r['J']),[]).append(r)
 rows=[]
 for (cap,menu,j),worlds in sorted(grouped.items()):
  for name in sorted({name for r in worlds for name in r['action_TV']}):
   data=[r for r in worlds if name in r['posterior']]
   if not data:continue
   saved_worlds=worlds;worlds=data
   em=float(np.mean([r['posterior']['exact']['mse'] for r in worlds]));nm=float(np.mean([r['posterior'][name]['mse'] for r in worlds]))
   rows.append(dict(label='known initial stock',capacity=cap,menu=menu,J=j,decoder=name,worlds=len(worlds),histories=sum(r['histories'] for r in worlds),complete_world_count=len(worlds)>=8,fast_four_world_count=len(worlds)>=4,basket_size_extrapolation=j>3,exact_RMSE=em**.5,neural_RMSE=nm**.5,absolute_added_MSE=nm-em,fractional_added_MSE=(nm-em)/em if em>1e-12 else None,exact_coverage=float(np.mean([r['posterior']['exact']['coverage'] for r in worlds])),neural_coverage=float(np.mean([r['posterior'][name]['coverage'] for r in worlds])),signed_displacement=float(np.mean([r['posterior'][name]['signed_displacement_vs_exact'] for r in worlds])),action_TV=float(np.mean([r['action_TV'][name]['mean'] for r in worlds]))))
   rows[-1]['checkpoint_sha256']=worlds[0]['checkpoints'][name]['sha256'];rows[-1]['checkpoint_step']=worlds[0]['checkpoints'][name]['step']
   worlds=saved_worlds
 rt.dump(OUT/'curves.json',dict(label='known initial stock',rows=rows))
 if rows:
  with (OUT/'curves.csv').open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
  # Standalone SVG curves, with explicit missing/partial cells and no smoothing.
  panels=[(cap,menu) for cap in (2,3,4) for menu in ('flat','all_units')]
  for metric in ('action_TV','neural_coverage','absolute_added_MSE'):
   parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="720" viewBox="0 0 1050 720">','<rect width="1050" height="720" fill="white"/>',f'<text x="25" y="25" font-size="17">Known initial stock: {metric}; J &gt; 3 extrapolation; curves require at least4 worlds</text>']
   for p,(cap,menu) in enumerate(panels):
    x=50+(p%3)*345;y=65+(p//3)*325;subset=[r for r in rows if r['capacity']==cap and r['menu']==menu and r['fast_four_world_count']]
    parts.append(f'<text x="{x}" y="{y}" font-size="14">capacity {cap}, {menu}</text>')
    if not subset:parts.append(f'<text x="{x}" y="{y+35}" font-size="12">Awaiting 4 worlds per J</text>');continue
    values=[r[metric] for r in subset];low=min(0,min(values));high=max(values)
    if metric=='neural_coverage':high=1.
    span=max(high-low,1e-12)
    parts.append(f'<path d="M{x},{y+20} V{y+245} H{x+275}" fill="none" stroke="black"/>')
    names=sorted({r['decoder'] for r in subset})
    for ni,name in enumerate(names):
     color=['#2360a0','#c45420','#238342','#782d91'][ni%4]
     data=sorted((r for r in subset if r['decoder']==name),key=lambda r:r['J']);points=[]
     for r in data:
      px=x+10+(r['J']-3)/17*255;py=y+235-(r[metric]-low)/span*205;points.append(f'{px},{py}');parts.append(f'<circle cx="{px}" cy="{py}" r="3" fill="{color}"/>')
     parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}"/>')
    parts.append(f'<text x="{x}" y="{y+265}" font-size="10">Legend: {" / ".join(names)}</text>')
    parts.append(f'<text x="{x}" y="{y+285}" font-size="11">vertical scale: {low:.4g} to {high:.4g}</text>')
   parts.append('</svg>');(OUT/f'{metric}_by_J.svg').write_text('\n'.join(parts))

def snapshot(names):
 out=json.loads((OUT/'snapshots.json').read_text()) if (OUT/'snapshots.json').exists() else {}
 for name in names:
  source=rt.OUT/({'original200':'posterior_kl_history/checkpoints/step_000200.pt','original375':'posterior_kl_history/checkpoints/step_000375.pt','second':'posterior_kl_second_runout/latest.pt','selected_original':'posterior_kl_history/best.pt','second300':'posterior_kl_second_runout/checkpoints/step_000300.pt'}[name])
  target=OUT/'snapshots'/f'{name}.pt';target.parent.mkdir(parents=True,exist_ok=True)
  if not target.exists():target.write_bytes(source.read_bytes())
  out[name]=dict(path=str(target),sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source=str(source),selection_wait=False)
 rt.dump(OUT/'snapshots.json',out);return out

def posterior(logs,truth):
 x=logs-logs.max(1,keepdims=True)
 if not np.isfinite(x).any(1).all():raise RuntimeError('History impossible on every K candidate')
 p=np.exp(x);p/=p.sum(1,keepdims=True);mean=p@GRID;cdf=p.cumsum(1);cdf[:,-1]=1
 low=GRID[(cdf<.05).sum(1)];high=GRID[(cdf<.95).sum(1)]
 return dict(mean=mean.tolist(),low=low.tolist(),high=high.tolist(),coverage=float(np.mean((low<=truth)&(truth<=high))),mse=float(np.mean((mean-truth)**2)),mean_width=float(np.mean(high-low)))

def load_actors(names):
 import torch
 from phase4_runout_product import RunoutProductPolicy
 from phase4_runout_second import RunoutSecondPolicy
 torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
 actors={};snapshots=snapshot(names)
 for name in names:
  cls=RunoutSecondPolicy if name.startswith('second') else RunoutProductPolicy
  if name not in names:continue
  state=torch.load(snapshots[name]['path'],weights_only=True,map_location='cpu');a=cls(state['width']);a.load_state_dict(state['state_dict']);a.eval();actors[name]=a;snapshots[name]['step']=state['step']
  a._checkpoint_metadata=dict(snapshots[name])
 rt.dump(OUT/'snapshots.json',snapshots);return actors

def world(s):
 from phase4_complete_world import complete_world
 from phase4_menu_inputs import scenario_menus
 return complete_world(s,scenario_menus(s),'cpu')[0]

def neural_likelihood(actor,w,data):
 import torch
 from phase4_basket import take_world
 h,t,j=data['stocks'].shape;stock=data['stocks'].reshape(-1,j);price=data['prices'].ravel();actions=data['actions'].reshape(-1,j);values=[]
 with torch.no_grad():
  for lo in range(0,len(stock),16):
   hi=min(lo+16,len(stock));batch=take_world(w,torch.zeros(hi-lo,dtype=torch.long));d=actor.distribution(batch,torch.tensor(stock[lo:hi],dtype=torch.float32),torch.tensor(price[lo:hi],dtype=torch.long))
   v=actor.log_prob(d,torch.tensor(actions[lo:hi],dtype=torch.long)[:,None,:])[:,0]
   values.extend(v.tolist())
 return np.asarray(values).reshape(h,t).sum(1)

def visited_TV(actor,w,m,data):
 import torch
 from collections import Counter
 frequencies=Counter((int(p),tuple(sorted(x))) for p,x in zip(data['prices'].ravel(),data['stocks'].reshape(-1,len(m['scenario'].items))))
 total=0.;maximum=0.;normalization=0.;item=m['scenario'].items[0]
 with torch.no_grad():
  for (price,stock),count in frequencies.items():
   counts=tuple(np.bincount(np.rint(np.asarray(stock)/item.quantum).astype(int),minlength=round(item.capacity/item.quantum)+1));state=m['lookup'][counts];lo,hi=m['starts'][state:state+2]
   d=actor.distribution(w,torch.tensor([stock],dtype=torch.float32),torch.tensor([price]));iterator=iter(representative_actions(m['scenario'],counts));tv=0.;mass=0.;offset=lo
   import itertools
   while True:
    actions=list(itertools.islice(iterator,256))
    if not actions:break
    logs=actor.log_prob(d,torch.tensor(np.array(actions),dtype=torch.long)[None])[0].numpy()
    predicted=np.exp(logs+m['logmult'][offset:offset+len(actions)])
    tv+=abs(predicted-m['mass'][price,offset:offset+len(actions)]).sum()/2;mass+=predicted.sum();offset+=len(actions)
   if offset!=hi:raise RuntimeError('Macro enumeration mismatch')
   normalization=max(normalization,abs(mass-1));total+=count*tv;maximum=max(maximum,tv)
 if normalization>1e-5:raise RuntimeError(f'Macro actor probabilities not normalized: {normalization}')
 return dict(mean=total/data['prices'].size,max=maximum,unique_visited_states=len(frequencies),max_normalization_error=normalization,weighting='Exact-history visitation, all macro actions with labelled multiplicities')

def run_cell(cap,j,menu,index,actors,pilot=False):
 path=OUT/'worlds'/f'{"_".join(actors)}_{cap}_{menu}_{j}_{index}.json'
 if path.exists():return
 started=time.perf_counter();usage=(.5,1.,1.5,2.)[index%4];truth=float(GRID[(0,1,2,3,4,5,7,8)[index]])
 s=scenario(j,cap,menu);s=replace(s,items=tuple(replace(it,usage=usage) for it in s.items),shared_order_cost=truth)
 teacher=cached_solve(s);data=simulate(teacher,8,156,seed=835000+cap*10000+j*100+index+(100000 if menu=='all_units' else 0))
 curves={name:[] for name in ('exact',*actors)}
 tv={name:visited_TV(actor,world(s),teacher,data) for name,actor in actors.items()}
 del teacher
 for k in GRID:
  candidate=replace(s,shared_order_cost=float(k));m=cached_solve(candidate);curves['exact'].append(exact_likelihood(m,data));del m
  w=world(candidate)
  for name,actor in actors.items():curves[name].append(neural_likelihood(actor,w,data))
 curves={name:np.stack(values,1) for name,values in curves.items()};post={name:posterior(values,truth) for name,values in curves.items()}
 for name in actors:
  post[name]['absolute_added_mse']=post[name]['mse']-post['exact']['mse'];post[name]['fractional_added_mse']=post[name]['absolute_added_mse']/post['exact']['mse'] if post['exact']['mse']>1e-12 else None
  post[name]['signed_displacement_vs_exact']=float(np.mean(np.asarray(post[name]['mean'])-post['exact']['mean']))
 result=dict(status='PASS',label='known initial stock',known_initial_stock=True,capacity=cap,J=j,menu=menu,index=index,true_K=truth,usage=usage,scenario=asdict(s),K_grid=GRID.tolist(),prior='uniform over K grid',histories=8,weeks=156,initial_stock=data['initial_stock'].tolist(),posterior=post,loglikelihood={n:v.tolist() for n,v in curves.items()},action_TV=tv,basket_size_extrapolation=j>3,usage_above_training_capacity_half=usage>cap/2,seconds=time.perf_counter()-started,pilot=pilot)
 rt.dump(path,result);print(json.dumps({k:result[k] for k in ('capacity','J','menu','index','seconds','posterior','action_TV')}),flush=True)
 result['checkpoints']={name:actor._checkpoint_metadata for name,actor in actors.items()};rt.dump(path,result)
 summarize()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');a=ap.parse_args()
 if json.loads((rt.OUT/'symmetric_known_stock/cpu_check.json').read_text())['status']!='PASS':raise RuntimeError('Known-stock CPU correctness required')
 names=['original200','original375','second']
 snapshot(names)  # Freeze weights available NOW, not after the scaling wait.
 if a.pilot:run_cell(2,3,'flat',2,load_actors(names),True);return
 # Serial CPU work: wait for scaling to release its workspace. No GPU job
 # is signalled, inspected for model outputs, or modified here.
 while json.loads((rt.OUT/'symmetric_domain_scaling/manifest.json').read_text())['status']!='COMPLETE':time.sleep(30)
 table=json.loads((rt.OUT/'symmetric_domain_scaling/table.json').read_text())['rows']
 actors=load_actors(names)
 rt.dump(OUT/'manifest.json',dict(status='RUNNING_FIRST_BLOCK',label='known initial stock',CPU_only=True,checkpoints={n:a._checkpoint_metadata for n,a in actors.items()}))
 for j in (3,5,10,15):
  if not any(r['capacity']==2 and r['menu']=='flat' and r['J']==j and r['status']=='PASS' for r in table):raise RuntimeError(f'First-block scaling cell J={j} did not solve')
  for index in (0,2,5,7):run_cell(2,j,'flat',index,actors)
 summarize()
 rt.dump(OUT/'first_block_curve.json',dict(label='known initial stock',status='COMPLETE',worlds_per_J=4,histories_per_world=8,rows=json.loads((OUT/'curves.json').read_text())['rows'],checkpoints={n:a._checkpoint_metadata for n,a in actors.items()}))
 print('FIRST_BLOCK_CURVE_READY: '+str(OUT/'first_block_curve.json'),flush=True)
 publish('Preserve first four-world known-stock curve')
 selected_first_blocks()
 for row in table:
  if row['status']!='PASS' or row['capacity'] not in (2,3):continue
  for index in range(8):
   run_cell(row['capacity'],row['J'],row['menu'],index,actors)
   selected_first_blocks()
 rt.dump(OUT/'manifest.json',dict(status='COMPLETE',label='known initial stock',CPU_only=True))
 while not all((OUT/f'{name}_first_block_selection.json').exists() for name in ('selected_original','second300')):
  selected_first_blocks();time.sleep(30)

def selected_first_blocks():
 import torch
 for name,decision in [('selected_original','original'),('second300','second')]:
  marker=OUT/f'{name}_first_block_selection.json'
  if marker.exists() or not ready(decision):continue
  actors=load_actors([name]);actor=actors[name]
  existing=json.loads((OUT/'snapshots.json').read_text())
  compared=['original200','original375'] if decision=='original' else ['second']
  already=any(existing[n].get('step')==actor._checkpoint_metadata['step'] for n in compared)
  if not already:
   for j in (3,5,10,15):
    for index in (0,2,5,7):run_cell(2,j,'flat',index,actors)
  rt.dump(marker,dict(status='ALREADY_EVALUATED' if already else 'FIRST_BLOCK_ONLY_COMPLETE',checkpoint=actor._checkpoint_metadata,expanded_block_rerun=False))
  publish(f'Preserve {name} first-block selection comparison')

def publish(message):
 import subprocess
 subprocess.run(['git','add','--',str(OUT)],check=True)
 subprocess.run(['git','commit','-m',message],check=True)
 subprocess.run([sys.executable,str(rt.ROOT/'scripts/push_phase4_code_backup.py')],check=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  rt.dump(OUT/'manifest.json',dict(status='FAILED',label='known initial stock',error=str(e),CPU_only=True));raise

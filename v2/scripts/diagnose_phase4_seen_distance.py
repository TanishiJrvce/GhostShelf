"""CPU-only step400 bias and permutation-aware training-distance diagnostics."""
import csv,hashlib,itertools,json,time
from pathlib import Path
import numpy as np
import torch
import phase4_runtime as rt
from train_phase4_extended_runout import cohort
from phase4_stream_pool import paths_for
from phase4_runout_product import RunoutProductPolicy
from phase4_observed_history import query_logs,score_observations
from diagnose_phase4_tempering import lse,posterior
from scipy.stats import spearmanr,rankdata
OUT=rt.OUT/'diagnostics_original400_seen_distance';LABEL='diagnostic, outside original design'

def primitives(g):
 index=g['coordinates'][0].index(g['truth'][0])*len(g['coordinates'][1])+g['coordinates'][1].index(g['truth'][1])
 r=g['records'][index]
 if 'scenario' not in r:
  # Compact history caches omit descriptive metadata. Reconstruct only the
  # deterministic primitives, not DP targets or simulated histories, and verify
  # the complete compiled menus against the immutable cached cash tables.
  from dataclasses import replace,asdict
  from phase4_history_data import independent_world,full_menus
  from phase4_menu_economics import compile_menu
  base=independent_world(g['seed']+3,3);menus=full_menus(base,0,np.random.default_rng(g['seed']))
  s=replace(base,items=(replace(base.items[0],usage=float(g['truth'][0])),)+base.items[1:],shared_order_cost=float(g['truth'][1]))
  for i,(item,menu) in enumerate(zip(s.items,menus)):
   compiled=compile_menu(menu,item.capacity,item.order_multiple);n=len(compiled['quantities'])
   if not torch.allclose(compiled['cash'],r['world']['cash'][0,i,:,:n],atol=1e-10,rtol=1e-10):raise RuntimeError('Reconstructed menus disagree with cache')
   if abs(float(r['world']['context'][0,i,5])-item.capacity)>1e-7:raise RuntimeError('Reconstructed capacity mismatch')
  return dict(seed=g['seed'],scenario=asdict(s),menus=menus)
 return dict(seed=g['seed'],scenario=r['scenario'],menus=r['menus'])

def means(e,n,coordinates):
 c,k=map(len,coordinates);grid=np.asarray(coordinates[1])
 ep=posterior(lse(e.reshape(-1,c,k),1)-np.log(c),grid)
 np_=posterior(lse(n.reshape(-1,c,k),1)-np.log(c),grid)
 return ep['mean'],np_['mean']

def bias_row(seed,truth,e,n):
 return dict(seed=seed,true_K=float(truth),exact_mean_K=float(np.mean(e)),neural_mean_K=float(np.mean(n)),signed_displacement=float(np.mean(n-e)),neural_minus_true=float(np.mean(n)-truth),histories=len(e),per_history_exact_mean=e.tolist(),per_history_neural_mean=n.tolist())

def summary(rows):
 positive=[r for r in rows if r['true_K']>0]
 return dict(label=LABEL,worlds=len(rows),positive_true_K_worlds=len(positive),positive_K_overestimated_vs_exact=sum(r['signed_displacement']>1e-8 for r in positive),positive_K_overestimated_vs_truth=sum(r['neural_minus_true']>1e-8 for r in positive),mean_signed_bias_vs_exact=float(np.mean([r['signed_displacement'] for r in rows])),positive_K_mean_signed_bias_vs_exact=float(np.mean([r['signed_displacement'] for r in positive])),roundoff_only_sign_tolerance=1e-8)

def fit_space(training,selection):
 allworlds=training+selection
 nb=max(len(m.get('breaks',[])) for w in allworlds for product in w['menus'] for m in product)
 npack=max(len(m.get('packs',[])) for w in allworlds for product in w['menus'] for m in product)
 names=['capacity','usage','line_cost','holding_rate','shortage_cost','quantum','order_multiple']+[f'price_{i}' for i in range(3)]
 cats=[]
 for regime in range(3):
  for kind in ('flat','all_units','incremental','pack','case'):cats.append(len(names));names.append(f'regime{regime}_menu_{kind}')
  names.extend([f'regime{regime}_{field}{i}' for i in range(nb) for field in ('break','discount')])
  names.extend([f'regime{regime}_pack{field}{i}' for i in range(npack) for field in ('quantity','cost')])
 def features(w):
  s=w['scenario'];local=[]
  for item,menus in zip(s['items'],w['menus']):
   v=[item[k] for k in ('capacity','usage','line_cost','holding_rate','shortage_cost','quantum','order_multiple')]+list(item['prices'])
   for menu in menus:
    v.extend(float(menu['model']==kind) for kind in ('flat','all_units','incremental','pack','case'))
    for i in range(nb):v.extend([menu.get('breaks',[])[i] if i<len(menu.get('breaks',[])) else 0,menu.get('discounts',[])[i] if i<len(menu.get('discounts',[])) else 0])
    for i in range(npack):v.extend([menu['packs'][i][k] if i<len(menu.get('packs',[])) else 0 for k in ('quantity','cost')])
   local.append(v)
  return np.array([s['shared_order_cost'],s['sigma'],s['beta'],*np.array(s['price_transition']).ravel()],float),np.array(local,float)
 train=[features(w) for w in training];global_values=np.stack([x[0] for x in train]);item_values=np.concatenate([x[1] for x in train])
 gm,gs=global_values.mean(0),global_values.std(0);lm,ls=item_values.mean(0),item_values.std(0)
 activeg=gs>1e-12*np.maximum(1,abs(gm));activel=ls>1e-12*np.maximum(1,abs(lm));categorical=np.zeros(len(names),bool);categorical[cats]=True
 ls[categorical]=1.;activel[categorical]=True
 def distance(a,b):
  ag,al=features(a);bg,bl=features(b)
  if np.any(abs(ag[~activeg]-bg[~activeg])>1e-10):return float('inf')
  cost=((ag[activeg]-bg[activeg])/gs[activeg])@((ag[activeg]-bg[activeg])/gs[activeg])
  best=float('inf')
  for p in itertools.permutations(range(3)):
   candidate=bl[list(p)]
   if np.any(abs(al[:,~activel]-candidate[:,~activel])>1e-10):continue
   best=min(best,float(np.sum(((al[:,activel]-candidate[:,activel])/ls[activel])**2)))
  return (cost+best)**.5
 scaling=dict(global_names=['shared_K','sigma','beta',*[f'P{i}{j}' for i in range(3) for j in range(3)]],global_mean=gm.tolist(),global_SD=gs.tolist(),item_names=names,item_mean=lm.tolist(),item_SD=ls.tolist(),active_global=activeg.tolist(),active_item=activel.tolist(),categorical_indices=cats,definition='Continuous primitives z-scaled by training-only population SD; item statistics pooled across products; menu-type one-hot remains0/1. Constant dimensions excluded only when matching; a mismatch gives infinite distance. Raw complete tier/pack primitives zero-padded to union schema; schema uses no fitted selection statistics. Distance minimizes Euclidean distance over all6 product permutations. Final score is mean of5 nearest distances. Identity/label order does not create novelty.')
 return distance,scaling

def main():
 torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');start=time.perf_counter()
 checkpoint=rt.OUT/'posterior_kl_history/checkpoints/step_000400.pt';sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
 state=torch.load(checkpoint,weights_only=True,map_location='cpu');actor=RunoutProductPolicy(state['width']);actor.load_state_dict(state['state_dict']);actor.eval()
 probe=json.loads((rt.OUT/'posterior_kl_history/probes/step_000400.json').read_text());seen=[r for r in probe['worlds'] if r['products']==3 and r['cohort']=='original156']
 seen_rows=[];original=[]
 rt.dump(OUT/'manifest.json',dict(status='RUNNING',label=LABEL,CPU_only=True,checkpoint_sha256=sha))
 for row in seen:
  g=cohort(row['seed'],3,row['histories'],'cpu','training_history');original.append(primitives(g));cache=OUT/'seen_curves'/f'{g["seed"]}.npz'
  if cache.exists():
   with np.load(cache,allow_pickle=False) as a:e,n=a['exact'],a['neural']
  else:
   es=[];ns=[]
   with torch.no_grad():
    for record in g['records']:
     logs=query_logs(actor,record['world'],record['plan'],'cpu',32);ns.append(score_observations(logs,record['plan'],prefixes=(156,))[0].numpy());es.append(record['exact'][156][0].numpy())
   e,n=np.stack(es,-1),np.stack(ns,-1);cache.parent.mkdir(parents=True,exist_ok=True);pending=cache.with_suffix('.pending.npz');np.savez_compressed(pending,exact=e,neural=n);pending.replace(cache)
  em,nm=means(e,n,g['coordinates']);seen_rows.append(bias_row(g['seed'],g['truth'][1],em,nm));rt.dump(OUT/'seen_bias.json',dict(label=LABEL,rows=seen_rows,summary=summary(seen_rows)))
 selection=[];selection_rows=[]
 saved=json.loads((rt.OUT/'posterior_kl_history/selection/step_000400.json').read_text())
 for row in saved['worlds']:
  if row['products']!=3:continue
  g=cohort(row['seed'],3,8,'cpu','selection');selection.append(primitives(g))
  with np.load(rt.OUT/f'diagnostics_original400/curves/{row["seed"]}.npz',allow_pickle=False) as a:
   grid=a['grid'];ep=posterior(a['exact'],grid);np_=posterior(a['neural'],grid)
  selection_rows.append(bias_row(row['seed'],g['truth'][1],ep['mean'],np_['mean']))
 rt.dump(OUT/'selection_bias.json',dict(label=LABEL,rows=selection_rows,summary=summary(selection_rows)))
 exposures={int(x) for x in state.get('exposures',{}).get('3',{})};training={w['seed']:w for w in original}
 for path in paths_for(3):
  seed=json.loads(path.with_name('manifest.json').read_text())['spec']['seed']
  if seed not in exposures:continue
  g=torch.load(path,weights_only=True,map_location='cpu');training[seed]=primitives(g)
 missing=exposures-set(training)
 if missing:raise RuntimeError(f'Exposed history worlds unavailable: {sorted(missing)}')
 reports={}
 for name,reference in [('original156_plus_actually_exposed_history_worlds',list(training.values())),('original156_only',original)]:
  distance,scaling=fit_space(reference,selection);rows=[]
  for w,bias in zip(selection,selection_rows):
   near=sorted([(distance(w,t),t['seed']) for t in reference])[:5]
   rows.append(dict(seed=w['seed'],canary=w['seed']==1740946,mean_5NN_distance=float(np.mean([d for d,s in near])),nearest5=[dict(seed=s,distance=d) for d,s in near],absolute_K_displacement=abs(bias['signed_displacement']),signed_K_displacement=bias['signed_displacement']))
  distances=[r['mean_5NN_distance'] for r in rows];errors=[r['absolute_K_displacement'] for r in rows];rho,p=spearmanr(distances,errors);ranks=rankdata(distances,method='average')
  for r,rank in zip(rows,ranks):r['distance_rank_ascending']=float(rank)
  reports[name]=dict(label=LABEL,reference_worlds=len(reference),reference_seeds=[w['seed'] for w in reference],scaling=scaling,rows=rows,spearman_rho=float(rho),spearman_p=float(p),canary_distance_rank=next(r['distance_rank_ascending'] for r in rows if r['canary']),selection_worlds=16,scope='History-supervision economic worlds only, not all policy-training draws')
  # JSON has no Infinity literal; retain out-of-support status explicitly.
  for r in rows:
   r['out_of_training_constant_support']=not np.isfinite(r['mean_5NN_distance'])
   if not np.isfinite(r['mean_5NN_distance']):r['mean_5NN_distance']=None
   for n in r['nearest5']:
    if not np.isfinite(n['distance']):n['distance']=None
 rt.dump(OUT/'distances.json',dict(label=LABEL,reports=reports))
 rt.dump(OUT/'manifest.json',dict(status='COMPLETE',label=LABEL,CPU_only=True,checkpoint_sha256=sha,seconds=time.perf_counter()-start,changes_to_training=False))
 print(json.dumps(dict(seen=summary(seen_rows),selection=summary(selection_rows),distance={k:dict(rho=v['spearman_rho'],p=v['spearman_p'],canary_rank=v['canary_distance_rank'],reference_worlds=v['reference_worlds']) for k,v in reports.items()})),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:rt.dump(OUT/'manifest.json',dict(status='FAILED',label=LABEL,error=str(e)));raise

"""Diagnostic, outside original design. CPU only; no changes to decoder/gate.

Raw curves were absent: owner fallback is a single24/8 world split, not4folds.
Temper consumption-marginal K likelihood; the K prior remains uniform.
"""
import hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
import phase4_runtime as rt
from train_phase4_extended_runout import cohort,data_hashes
from phase4_runout_product import RunoutProductPolicy
from phase4_observed_history import query_logs,score_observations

OUT=rt.OUT/'diagnostics_original400';LABEL='diagnostic, outside original design'
TAUS=[1.,.9,.8,.7,.6,.5,.4,.3]
def lse(a,axis=-1):
 maximum=a.max(axis,keepdims=True)
 return np.squeeze(maximum+np.log(np.exp(a-maximum).sum(axis,keepdims=True)),axis)
def posterior(curve,grid,tau=1.):
 logs=tau*curve;logs-=logs.max(1,keepdims=True);p=np.exp(logs);p/=p.sum(1,keepdims=True)
 cdf=p.cumsum(1);cdf[:,-1]=1
 low=grid[(cdf<.05).sum(1)];high=grid[(cdf<.95).sum(1)]
 return dict(mean=p@grid,low=low,high=high,width=high-low,mass0=p[:,0])
def measures(rows,tau):
 exact_error=[];neural_error=[];coverage=[];width=[];ewidth=[];signed=[];ecoverage=[]
 for r in rows:
  e=posterior(r['exact'],r['grid']);n=posterior(r['neural'],r['grid'],tau);truth=r['truth']
  exact_error.extend((e['mean']-truth)**2);neural_error.extend((n['mean']-truth)**2)
  coverage.extend((n['low']<=truth)&(truth<=n['high']));ecoverage.extend((e['low']<=truth)&(truth<=e['high']))
  width.extend(n['width']);ewidth.extend(e['width']);signed.extend(n['mean']-e['mean'])
 em=float(np.mean(exact_error));nm=float(np.mean(neural_error))
 return dict(label=LABEL,worlds=len(rows),histories=len(coverage),tau=tau,exact_K_RMSE=em**.5,neural_K_RMSE=nm**.5,absolute_added_MSE=nm-em,fractional_added_MSE=(nm-em)/em if em>1e-12 else None,coverage90=float(np.mean(coverage)),exact_coverage90=float(np.mean(ecoverage)),mean_interval_width=float(np.mean(width)),exact_mean_interval_width=float(np.mean(ewidth)),mean_signed_displacement=float(np.mean(signed)))

def attraction(rows):
 worlds=[];total=0.;flagged=0.;positive_total=0.;positive_flagged=0.
 for r in rows:
  e=posterior(r['exact'],r['grid']);n=posterior(r['neural'],r['grid'])
  delta=float(np.sum((n['mean']-r['truth'])**2-(e['mean']-r['truth'])**2))
  flag=float(n['mass0'].mean())>.5 and float(e['mass0'].mean())<.1
  total+=delta;flagged+=delta*flag;positive_total+=max(delta,0);positive_flagged+=max(delta,0)*flag
  worlds.append(dict(label=LABEL,seed=r['seed'],probe_world=r['probe'],canary=r['seed']==1740946,exact_mean_K=float(e['mean'].mean()),neural_mean_K=float(n['mean'].mean()),signed_displacement=float(np.mean(n['mean']-e['mean'])),neural_mass_K0=float(n['mass0'].mean()),exact_mass_K0=float(e['mass0'].mean()),K0_collapse_flag=flag,added_squared_error_sum=delta,per_history=dict(exact_mean_K=e['mean'].tolist(),neural_mean_K=n['mean'].tolist(),neural_mass_K0=n['mass0'].tolist(),exact_mass_K0=e['mass0'].tolist())))
 return dict(label=LABEL,worlds=worlds,world_count=len(worlds),collapsed_world_count=sum(w['K0_collapse_flag'] for w in worlds),share_of_net_total_added_MSE=flagged/total if abs(total)>1e-12 else None,share_of_positive_world_excess_MSE=positive_flagged/positive_total if positive_total>1e-12 else None,net_added_squared_error_sum=total,flagged_added_squared_error_sum=flagged,criterion='Flag world if its mean neural posterior mass at K0>.5 and mean exact mass<.1. Histories retained separately. Net-error share is signed and can exceed100% if other worlds reduce error.')

def main():
 torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
 checkpoint=rt.OUT/'posterior_kl_history/checkpoints/step_000400.pt';sha=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
 saved=json.loads((rt.OUT/'posterior_kl_history/selection/step_000400.json').read_text())
 probe=json.loads((rt.OUT/'posterior_kl_history/probes/step_000400.json').read_text());heldout={r['seed'] for r in probe['worlds'] if r['cohort']=='heldout156'}
 state=torch.load(checkpoint,weights_only=True,map_location='cpu');actor=RunoutProductPolicy(state['width']);actor.load_state_dict(state['state_dict']);actor.eval()
 rows=[];start=time.perf_counter()
 identity=dict(checkpoint_sha256=sha,evaluator_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),data_sources=data_hashes(),label=LABEL)
 rt.dump(OUT/'manifest.json',dict(status='RUNNING',**identity,split='24 tuning worlds/8 probe worlds excluded from tuning; balanced12/4 per basket size',reason='Raw neural likelihood curves absent; owner-approved single-split fallback',CPU_only=True,training_unchanged=True))
 for original in saved['worlds']:
  seed=original['seed'];j=original['products'];cache=OUT/'curves'/f'{seed}.npz';meta=cache.with_suffix('.json')
  if cache.exists() and meta.exists() and json.loads(meta.read_text())['identity']==identity:
   with np.load(cache,allow_pickle=False) as f:r={k:f[k] for k in f.files}
  else:
   g=cohort(seed,j,8,'cpu','selection');exact=[];neural=[]
   with torch.no_grad():
    for record in g['records']:
     logs=query_logs(actor,record['world'],record['plan'],'cpu',32)
     neural.append(score_observations(logs,record['plan'],prefixes=(156,))[0].numpy());exact.append(record['exact'][156][0].numpy())
   e=np.stack(exact,-1);n=np.stack(neural,-1);c,k=map(len,g['coordinates']);grid=np.array(g['coordinates'][1],float)
   r=dict(exact=lse(e.reshape(8,c,k),1)-np.log(c),neural=lse(n.reshape(8,c,k),1)-np.log(c),grid=grid,truth=np.array(g['truth'][1]))
   cache.parent.mkdir(parents=True,exist_ok=True);pending=cache.with_suffix('.npz.pending')
   with pending.open('wb') as stream:np.savez_compressed(stream,**r,exact_joint=e,neural_joint=n);stream.flush();os.fsync(stream.fileno())
   pending.replace(cache);rt.dump(meta,dict(status='COMPLETE',identity=identity,seed=seed,products=j,histories=8))
  r.update(seed=seed,products=j,probe=seed in heldout);rows.append(r)
  rt.dump(OUT/'progress.json',dict(label=LABEL,worlds_done=len(rows),worlds_total=32,seconds=time.perf_counter()-start))
 # Quantify reproduction of the original CPU/GPU baseline rather than hide it.
 comparisons=[]
 for j in (2,3):
  subset=[r for r in rows if r['products']==j];tune=[r for r in subset if not r['probe']];test=[r for r in subset if r['probe']]
  if len(tune)!=12 or len(test)!=4:raise RuntimeError('Single split is not12/4 worlds per basket size')
  candidates=[measures(tune,tau) for tau in TAUS]
  chosen=min(candidates,key=lambda m:abs(m['mean_interval_width']-m['exact_mean_interval_width']))['tau']
  full=measures(subset,1.);baseline=saved['by_products'][str(j)]
  comparisons.append(dict(label=LABEL,products=j,chosen_tau=chosen,tie_rule='First in descending tau order, so least tempering among width ties',tuning_candidates=candidates,before=measures(test,1.),after=measures(test,chosen),baseline_reproduction=dict(recomputed_coverage=full['coverage90'],saved_coverage=baseline['coverage90'][1],recomputed_neural_RMSE=full['neural_K_RMSE'],saved_neural_RMSE=baseline['neural_rmse'][1])))
 rt.dump(OUT/'tempering.json',dict(label=LABEL,method='single split fallback, NOT cross-fitting; temper marginal K likelihood after uniform consumption integration',comparisons=comparisons,checkpoint_sha256=sha))
 triples=[r for r in rows if r['products']==3]
 rt.dump(OUT/'K0_attraction.json',dict(label=LABEL,selection=attraction(triples),excluded_probe_subset=attraction([r for r in triples if r['probe']]),overlap_note='Four probe worlds are included in the sixteen selection worlds. Do not double-count as20 independent worlds.'))
 rt.dump(OUT/'manifest.json',dict(status='COMPLETE',**identity,CPU_only=True,seconds=time.perf_counter()-start,training_unchanged=True))
 print(json.dumps(comparisons),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  rt.dump(OUT/'manifest.json',dict(status='FAILED',label=LABEL,error=str(e)));raise

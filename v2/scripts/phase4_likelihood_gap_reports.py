"""Read-only checkpoint evaluation; never edits a running trainer or its hashes.

The inference model is a discrete K grid. Report explicitly labelled linear
interpolation of consumption-marginal log likelihood at each history's exact
posterior-mean K; do not pretend this solves a new off-grid dynamic programme.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import phase4_runtime as rt
import train_phase4_extended_runout as base
from phase4_observed_history import query_logs,score_observations
from phase4_runout_product import RunoutProductPolicy
from phase4_runout_second import RunoutSecondPolicy

def gap(exact,neural,coordinates):
 c,k=map(len,coordinates);grid=np.asarray(coordinates[1],float)
 if grid[0]!=0:raise ValueError('K=0 must be on the inference grid')
 e=exact.reshape(-1,c,k);n=neural.reshape(-1,c,k)
 mean=(torch.softmax(exact,-1).reshape(-1,c,k).sum(1)*torch.tensor(grid)).sum(1).numpy()
 def values(x):
  marginal=(torch.logsumexp(x,1)-np.log(c)).numpy()
  return [float(row[0]-np.interp(m,grid,row)) for m,row in zip(mean,marginal)]
 eg,ng=values(e),values(n)
 return dict(exact_posterior_mean_K_per_history=mean.tolist(),exact_gap_per_history=eg,neural_gap_per_history=ng,
             exact_gap_sum=sum(eg),neural_gap_sum=sum(ng),histories=len(mean),
             definition='sum_h[log L_h(K=0)-log L_h(exact posterior mean K_h)]; consumption marginalized uniformly',
             evaluation='Piecewise-linear interpolation of log likelihood on the existing K grid, not off-grid planner evaluation',K_grid=grid.tolist())

@torch.no_grad()
def world_gap(actor,seed,histories):
 g=base.cohort(seed,3,histories,'cpu','selection');e=[];n=[]
 for r in g['records']:
  logs=query_logs(actor,r['world'],r['plan'],'cpu',32)
  n.append(score_observations(logs,r['plan'],prefixes=(156,))[0]);e.append(r['exact'][156][0])
 return dict(seed=seed,canary=seed==1740946,**gap(torch.stack(e,-1),torch.stack(n,-1),g['coordinates']))

def enrich(folder,step,selection=False):
 source=folder/('selection' if selection else 'probes')/f'step_{step:06d}.json'
 result=json.loads(source.read_text());dest=folder/'likelihood_gap_reports'/f'{"selection" if selection else "probe"}_{step:06d}.json'
 if dest.exists():return
 checkpoint=folder/'checkpoints'/f'step_{step:06d}.pt'
 state=torch.load(checkpoint,weights_only=True,map_location='cpu')
 cls=RunoutSecondPolicy if folder.name=='posterior_kl_second_runout' else RunoutProductPolicy
 actor=cls(state['width']);actor.load_state_dict(state['state_dict']);actor.eval()
 rows=result['rows'] if 'rows' in result else result.get('worlds',[])
 # Selection summarize() stores raw world rows under worlds; probes also do.
 if not rows:raise RuntimeError('No per-world rows in saved result')
 chosen=[r for r in rows if r['products']==3 and (selection or r.get('cohort')=='heldout156')]
 values=[world_gap(actor,r['seed'],r['histories']) for r in chosen]
 rt.dump(dest,dict(step=step,checkpoint=str(checkpoint),worlds=values,selection=selection))
 result['likelihood_gap_diagnostics']=dict(report=str(dest),worlds=values)
 rt.dump(source,result)
 if not selection:
  report=folder/'probe_reports'/f'step_{step:06d}.report.json'
  if report.exists():
   d=json.loads(report.read_text());d['likelihood_gap_diagnostics']=result['likelihood_gap_diagnostics'];rt.dump(report,d)

def main():
 from phase4_evaluation_journal import install
 install()
 ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');a=ap.parse_args()
 torch.set_num_threads(1)
 if a.check:
  e=torch.tensor([[0.,0.,0.]],dtype=torch.float64)
  d=gap(e,e,[[1.],[0.,1.,2.]])
  assert d['exact_gap_sum']==0 and d['neural_gap_sum']==0 and d['exact_posterior_mean_K_per_history']==[1.]
  print('PASS: flat identity, exact mean and zero gap');return
 second=rt.OUT/'posterior_kl_second_runout'
 starts={name:(json.loads((rt.OUT/name/'progress.json').read_text())['step']//25+1)*25 for name in ('posterior_kl_history','posterior_kl_second_runout')}
 while True:
  checkpoint=second/'checkpoints/step_000300.pt'
  if checkpoint.exists() and not (second/'selection/step_000300.json').exists():
   state=torch.load(checkpoint,weights_only=True,map_location='cpu');actor=RunoutSecondPolicy(state['width']);actor.load_state_dict(state['state_dict'])
   base.OUT=second
   base.selection(actor,argparse.Namespace(selection_worlds=32,selection_histories=8,device='cpu',chunk=32),300)
  for name in ('posterior_kl_history','posterior_kl_second_runout'):
   folder=rt.OUT/name
   for p in sorted((folder/'probes').glob('step_*.json')):
    step=int(p.stem.split('_')[-1])
    if step<starts[name]:continue
    if (folder/'probe_reports'/f'step_{step:06d}.json').exists():enrich(folder,step)
   for step in (300,400):
    if (folder/'selection'/f'step_{step:06d}.json').exists():enrich(folder,step,True)
  original=rt.OUT/'posterior_kl_history/selection/step_000400.json'
  comparison=second/'selection/comparison_second300_original400.json'
  if original.exists() and (second/'selection/step_000300.json').exists() and not comparison.exists():
   rt.dump(comparison,dict(original400=json.loads(original.read_text()),second300=json.loads((second/'selection/step_000300.json').read_text()),same_worlds=True,histories_per_world=8,worlds_per_basket_size=16,final_calibration=False))
  time.sleep(15)
if __name__=='__main__':main()

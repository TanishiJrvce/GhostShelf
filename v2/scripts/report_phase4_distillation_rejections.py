"""Post-build, low-priority rejection audit. Never modifies target build/data.

Whole-state fit rejections are stratified by current-stock runout ties.
Post-order ties vary by action: supply exact-policy-weighted tied/untied fit
equivalents as a separate analysis, not a misleading binary state label.
"""
import ctypes,os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
kernel=ctypes.windll.kernel32;kernel.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_ulong]
if not kernel.SetPriorityClass(ctypes.c_void_p(-1),0x4000):raise ctypes.WinError()
import argparse,json,sqlite3,time
from collections import defaultdict
import numpy as np
import torch
import phase4_runtime as rt
from diagnose_phase4_free_projection_recovery import teacher
OUT=rt.OUT/'projection_distillation'

def disjoint():
 spec=json.loads((OUT/'target_worlds.json').read_text());training={r['seed'] for r in spec['worlds']}
 evaluation=set(range(1550931,1550935))|set(range(1551931,1551935))
 selection={r['seed'] for r in json.loads((rt.OUT/'posterior_kl_history/selection/step_000400.json').read_text())['worlds']}
 if len(training)!=32 or training&evaluation or training&selection:raise RuntimeError('Distillation split overlap')
 result=dict(status='PASS',training_worlds=sorted(training),evaluation_worlds=sorted(evaluation),selection_worlds=sorted(selection),training_evaluation_intersection=[],training_selection_intersection=[])
 rt.dump(OUT/'world_exclusion_check.json',result);return result

def ties(seed,candidate):
 dest=OUT/'tie_reference'/f'{seed}_{candidate}.npz'
 if dest.exists():
  with np.load(dest,allow_pickle=False) as a:return a['current'],a['postorder']
 record=torch.load(OUT/f'candidates/{seed}_{candidate}.pt',weights_only=True,map_location='cpu');m=teacher(dict(world=record['world']))
 w=m['world'];stock=m['inventory'].numpy();usage=w['context'][0,:,4].numpy()
 cover=stock/usage[None];current=np.sum(np.isclose(cover,cover.min(-1)[:,None],atol=1e-10,rtol=0),axis=-1)>=2
 after=(stock[:,None]+m['physical_quantities'].numpy()[None])/usage[None,None]
 action_tie=np.sum(np.isclose(after,after.min(-1)[:,:,None],atol=1e-10,rtol=0),axis=-1)>=2
 postorder=(m['teacher_logs'].exp().numpy()*action_tie[None]).sum(-1)
 if not np.isfinite(postorder).all() or postorder.min()< -1e-10 or postorder.max()>1+1e-10:raise RuntimeError('Invalid exact tie probability')
 dest.parent.mkdir(parents=True,exist_ok=True);pending=dest.with_suffix('.pending.npz');np.savez_compressed(pending,current=current,postorder=postorder);pending.replace(dest)
 return current,postorder

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wait',action='store_true');ap.add_argument('--split-only',action='store_true');a=ap.parse_args();torch.set_num_threads(1);disjoint()
 if a.split_only:print('PASS:32 training worlds disjoint from8 evaluation and32 selection worlds');return
 while json.loads((OUT/'targets_manifest.json').read_text())['status']!='COMPLETE':
  if not a.wait:raise RuntimeError('Target build not complete; do not report partial rejection counts as final')
  if json.loads((OUT/'targets_manifest.json').read_text())['status']=='FAILED':raise RuntimeError('Target build failed')
  time.sleep(30)
 rt.dump(OUT/'rejection_report_progress.json',dict(status='RUNNING',priority='BELOW_NORMAL',CPU_only=True))
 db=sqlite3.connect('file:'+str(OUT/'targets.sqlite')+'?mode=ro',uri=True);db.execute('PRAGMA query_only=ON')
 grouped=list(db.execute('SELECT seed,candidate,price,accepted,count(*) FROM targets GROUP BY seed,candidate,price,accepted'))
 total=sum(r[-1] for r in grouped);spec=json.loads((OUT/'target_worlds.json').read_text());expected=sum(w['states_per_candidate']*w['candidates'] for w in spec['worlds'])
 if total!=expected:raise RuntimeError(f'Incomplete target table: {total}/{expected}')
 whole=defaultdict(lambda:[0.,0.]);weighted=defaultdict(lambda:[0.,0.]);geometry={};processed=0
 for seed,candidate,price,state,accepted,raw in db.execute('SELECT seed,candidate,price,stock,accepted,metrics FROM targets'):
  if (seed,candidate) not in geometry:
   geometry[(seed,candidate)]=ties(seed,candidate)
   rt.dump(OUT/'rejection_report_progress.json',dict(status='RUNNING',candidate_geometries=len(geometry),fits_processed=processed))
  current,post=geometry[(seed,candidate)];tied=bool(current[state]);mass=float(post[price,state]);k=json.loads(raw)['K'];bin_='K=0' if k==0 else ('0<K<=1' if k<=1 else ('1<K<=2' if k<=2 else 'K>2'))
  for key in [('all',),('world',seed),('K_bin',bin_),('current_tie',tied),('price',price),('cross',seed,bin_,tied,price)]:whole[key][0]+=1;whole[key][1]+=not accepted
  for flag,weight in [(True,mass),(False,1-mass)]:
   for key in [('postorder_tie',flag),('postorder_cross',seed,bin_,flag,price)]:weighted[key][0]+=weight;weighted[key][1]+=weight*(not accepted)
  processed+=1
 db.close()
 rows=[dict(stratum=list(key),fits=int(value[0]),rejected=int(value[1]),fraction_rejected=value[1]/value[0]) for key,value in whole.items()]
 action_rows=[dict(stratum=list(key),fit_equivalents=value[0],rejected_fit_equivalents=value[1],fraction_rejected=value[1]/value[0] if value[0]>0 else None) for key,value in weighted.items()]
 flagged=[r for r in rows if r['stratum'][0]=='world' and r['fraction_rejected']>.05]
 result=dict(status='COMPLETE',CPU_only=True,whole_state_fit_breakdowns=rows,postorder_exact_policy_weighted_breakdowns=action_rows,worlds_above_5_percent_rejection=flagged,fit_count=total,expected_fit_count=expected,current_tie_definition='At pre-order stock: two or more products share minimum stock/usage. Exact ties up to1e-10 numerical tolerance.',postorder_tie_definition='Two or more products share minimum(stock+order)/usage; probability from exact joint policy. Counts here are fractional fit equivalents, because every whole-state fit covers multiple baskets.',loss_mask_contract='Rejection removes supervised G/phi loss only. Policy agreement and posterior-KL use independent unfiltered records/histories. No target eligibility flag may filter those inputs.')
 rt.dump(OUT/'rejection_report.json',result)
 text=['# Projection target rejection report','',f'Completed fits: {total}.', '', 'Whole-state ties use pre-order cover. Post-order ties vary by basket and are reported as exact-policy-weighted fit equivalents; the two analyses are distinct.','', '| Breakdown | Fits | Rejected | Rejected fraction |','|---|---:|---:|---:|']
 for r in rows:
  if r['stratum'][0]!='cross':text.append(f"| {r['stratum']} | {r['fits']} | {r['rejected']} | {r['fraction_rejected']:.2%} |")
 text+=['','Worlds above5% rejection: '+json.dumps(flagged),'','Rejected states receive zero supervised potential loss, but remain eligible for the unchanged policy-KL and posterior-KL samplers. This report is required before GPU training.']
 (OUT/'rejection_report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
 rt.dump(OUT/'rejection_report_progress.json',dict(status='COMPLETE',fits_processed=processed))
 print(json.dumps(dict(status='COMPLETE',total=total,flagged_worlds=flagged)),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:rt.dump(OUT/'rejection_report_error.json',dict(status='FAILED',error=str(e)));raise

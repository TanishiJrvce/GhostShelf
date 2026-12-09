"""Post-selection diagnostics only; the existing primary gate stays unchanged."""
import argparse,hashlib,json,subprocess,sys,time
import phase4_runtime as rt

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args();out=rt.OUT/a.run;p=out/'selection/step_000400.json'
 while not p.exists():
  m=out/'train_manifest.json'
  if m.exists() and json.loads(m.read_text()).get('status') in ('FAILED','STOPPED_NO_FULL_HISTORY_IMPROVEMENT'):return
  time.sleep(15)
 data=json.loads(p.read_text());base=json.loads((rt.OUT/'extended_runout_history/selection/step_000200.json').read_text())
 scales=json.loads((rt.OUT/'acceptance_derivation/checkpoint_comparison.json').read_text())
 exact=next(r['metrics'] for r in scales['comparisons'] if r['name']=='original_selection_200')
 assert {r['seed'] for r in data['worlds']}=={r['seed'] for r in base['worlds']}
 rows=[]
 for r in data['worlds']:
  before=next(v for v in base['worlds'] if v['seed']==r['seed']);history=[before['signed_neural_minus_exact'][1]]
  for probe in (out/'probes').glob('step_*.json'):
   q=json.loads(probe.read_text())
   history.extend(v['recovery']['signed_neural_minus_exact'][1] for v in q['worlds'] if v['seed']==r['seed'] and v['cohort']=='heldout156')
  bias=r['signed_neural_minus_exact'][1];history.append(bias)
  rows.append(dict(products=r['products'],seed=r['seed'],K_bias=bias,posterior_KL=r['history_diagnostics']['prefixes']['156']['posterior_kl'],constant_bias_flag=max(history)-min(history)<=1e-6,compared_checkpoints=len(history),bias_range=max(history)-min(history)))
 diag={}
 for j in (2,3):
  group=[r for r in rows if r['products']==j];mean=sum(r['K_bias'] for r in group)/len(group);sd=next(r['K_exact_posterior_rms_SD'] for r in exact if r['products']==j)
  diag[str(j)]=dict(mean_signed_bias=mean,exact_posterior_RMS_SD=sd,mean_bias_over_exact_posterior_RMS_SD=mean/sd,max_absolute_world_bias=max(abs(r['K_bias']) for r in group),posterior_TV_lower_bound=max(abs(r['K_bias']) for r in group)/4)
 result=dict(primary_gate_passed=data['primary_gate_passed'],primary_by_products=data['by_products'],diagnostics=diag,worlds_sorted_by_bias=sorted(rows,key=lambda r:(r['products'],r['K_bias'])),worlds_sorted_by_KL=sorted(rows,key=lambda r:r['posterior_KL'],reverse=True),gate='UNCHANGED: added K MSE<=10%,nominal90coverage>=85%',K_grid_limitation='K0.5 grid may understate uncertainty for continuous K; SD diagnostics are conditional on this declared grid. No derived gate adopted.',SD_source='Same exact32selection worlds x8histories, cached step200 exact likelihoods; RMS of exact posterior SDs.')
 target=out/'reports/selection400_diagnostics.json';rt.dump(target,result)
 subprocess.run(['git','add','--',str(target),str(p)],check=True);subprocess.run(['git','commit','-m',f'Preserve {a.run}400 selection diagnostics'],check=True);subprocess.run([sys.executable,str(rt.ROOT/'scripts/push_phase4_code_backup.py')],check=True);print(json.dumps(result),flush=True)
if __name__=='__main__':main()

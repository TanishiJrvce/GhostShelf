"""CPU-only oracle-projection recovery on the original156 seen history worlds.

Fits exact action-policy targets at each candidate K/usage and queried state.
This is a deliberately optimistic state-specific capacity diagnostic, not a
deployable decoder, unseen-world result, or history-supervised free optimum.
"""
import argparse,hashlib,io,json,sqlite3,time
from pathlib import Path
import numpy as np
import torch
import phase4_runtime as rt
from train_phase4_extended_runout import cohort,data_hashes
from phase4_menu_economics import local_economics
from phase4_observed_history import score_observations
from phase4_free_history_projection import fit,logsum
from diagnose_phase4_seen_distance import means

OUT=rt.OUT/'free_projection_recovery400';LABEL='diagnostic, outside original design'

def teacher(record):
 from phase4_complete_world import prepare_complete
 from phase4_train_joint_value import control_target
 from phase4_joint_value import soft_policy_from_table
 with torch.no_grad():
  m=prepare_complete(record['world']);v,_=control_target(m);_,logs,_=soft_policy_from_table(m,v)
  actions=m['actions'];physical=torch.stack([record['world']['quantities'][0,j,actions[:,j]] for j in range(actions.shape[1])],-1)
  return dict(record,teacher_logs=logs,inventory=m['inventory'],actions=actions,physical_quantities=physical,products=actions.shape[1])

def fixture_identity():
 old=[];new=[];base=Path('C:/Users/jtani/Downloads/POME_EL_v2/v2/data/simulated/phase4/joint_value')
 for j in (2,3):
  folder=base/f'critic_train_{j}';meta=json.loads((folder/'manifest.json').read_text());scenarios=json.loads((folder/'scenarios.json').read_text())
  for index in (1,2,3,4):old.append(dict(products=j,dataset_seed=meta['seed'],zero_based_dataset_index=index,scenario_sha256=hashlib.sha256(json.dumps(scenarios[index],sort_keys=True).encode()).hexdigest()))
 probe=json.loads((rt.OUT/'posterior_kl_history/probes/step_000400.json').read_text())
 for r in probe['worlds']:
  if r['products']!=3 or r['cohort']!='original156':continue
  g=cohort(r['seed'],3,r['histories'],'cpu','training_history');idx=g['coordinates'][0].index(g['truth'][0])*len(g['coordinates'][1])+g['coordinates'][1].index(g['truth'][1])
  new.append(dict(products=3,seed=r['seed'],histories=r['histories'],scenario_sha256=hashlib.sha256(json.dumps(g['records'][idx]['scenario'],sort_keys=True).encode()).hexdigest()))
 result=dict(label=LABEL,same_fixtures=False,old_fixtures=old,current_seen_fixtures=new,scenario_hash_overlap=sorted(set(w['scenario_sha256'] for w in old)&set(w['scenario_sha256'] for w in new)),note='Earlier projection summaries did not save fitted potentials. New state-specific potentials are fitted for every candidate in the seen-world inference grids.')
 rt.dump(OUT/'fixture_identity.json',result);return new

def save_state(db,key,result,valid):
 arrays=dict(valid=valid,logs=result['logs'])
 for i,f in enumerate(result['features']):
  for name in ('values','inverse','potential'):arrays[f'{i}_{name}']=f[name]
 stream=io.BytesIO();np.savez_compressed(stream,**arrays)
 detail={k:result[k] for k in ('TV','cycles','marginal_residual','log_marginal_residual','converged','zero_K')}
 db.execute('INSERT INTO fits VALUES(?,?,?)',(key,stream.getvalue(),json.dumps(detail)));db.commit()

def state_fit(db,record,price,stock,kind,key):
 old=db.execute('SELECT arrays,metrics FROM fits WHERE id=?',(key,)).fetchone()
 if old:
  with np.load(io.BytesIO(old[0]),allow_pickle=False) as a:valid=a['valid'];logs=a['logs']
  return valid,logs,json.loads(old[1])
 inventory=record['inventory'];state=int(torch.argmin(abs(inventory-stock).sum(-1)))
 if float(abs(inventory[state]-stock).max())>1e-9:raise RuntimeError('History query is not on stock grid')
 target=record['teacher_logs'][price,state].numpy();valid=np.flatnonzero(np.isfinite(target))
 w=record['world'];local=local_economics(w,stock[None].float(),torch.tensor([price]))
 actions=record['actions'].numpy();baseline=sum(local['base_q'][0,j,record['actions'][:,j]].numpy() for j in range(record['products']))
 baseline+=float(w['shared'][0])*(actions>0).any(-1);baseline=-baseline/float(w['sigma'][0])
 physical=record['physical_quantities'].numpy();cover=(stock.numpy()[None,:]+physical)/w['context'][0,:,4].numpy()[None,:]
 fitted=fit(target[valid],baseline[valid],cover[valid],second=kind=='second_runout_phi',zero_K=float(w['shared'][0])==0)
 save_state(db,key,fitted,valid);return valid,fitted['logs'],{k:fitted[k] for k in ('TV','cycles','marginal_residual','log_marginal_residual','converged','zero_K')}

def one_world(row,db,kind,pilot=False):
 seed=row['seed'];g=cohort(seed,3,row['histories'],'cpu',row.get('role','training_history'));path=OUT/'worlds'/f'{seed}_{kind}.json'
 if path.exists():return
 exact=[];projected=[];diagnostics=[];start=time.perf_counter()
 for candidate,record in enumerate(g['records']):
  record=teacher(record)
  plan=record['plan'];scores=[];physical=record['physical_quantities'].numpy()
  for q,(stock,price,quantity) in enumerate(zip(plan['query_stock'],plan['query_price'],plan['query_quantities'])):
   statekey=json.dumps([seed,candidate,kind,int(price),stock.tolist()])
   valid,logs,detail=state_fit(db,record,int(price),stock,kind,statekey)
   selected=np.flatnonzero((abs(physical[valid]-quantity.numpy()[None,:])<1e-9).all(-1))
   if not len(selected):raise RuntimeError('Observed physical basket absent from free policy support')
   scores.append(logsum(logs[selected]));diagnostics.append(detail)
  projected.append(score_observations(torch.tensor(scores,dtype=torch.float64),plan,prefixes=(156,))[0].numpy());exact.append(record['exact'][156][0].numpy())
  rt.dump(OUT/'progress.json',dict(label=LABEL,seed=seed,family=kind,candidates_done=candidate+1,candidates_total=len(g['records']),fitted_query_states=len(diagnostics),seconds=time.perf_counter()-start))
 e,n=np.stack(exact,-1),np.stack(projected,-1);em,nm=means(e,n,g['coordinates'])
 if row.get('role')=='selection':
  with np.load(rt.OUT/f'diagnostics_original400/curves/{seed}.npz',allow_pickle=False) as cached:
   ne,nn_=means(cached['exact_joint'],cached['neural_joint'],g['coordinates'])
  nn=dict(neural_mean_K=float(nn_.mean()),signed_displacement=float((nn_-ne).mean()))
 else:
  network=json.loads((rt.OUT/'diagnostics_original400_seen_distance/seen_bias.json').read_text());nn=next(r for r in network['rows'] if r['seed']==seed)
 result=dict(label=LABEL,seed=seed,family=kind,histories=g['histories'],weeks=156,truth_K=g['truth'][1],exact_posterior_mean_K=float(em.mean()),free_posterior_mean_K=float(nm.mean()),network400_posterior_mean_K=nn['neural_mean_K'],exact_displacement_vs_exact=0.,free_signed_displacement=float((nm-em).mean()),free_RMS_displacement=float(np.sqrt(np.mean((nm-em)**2))),network400_signed_displacement=nn['signed_displacement'],per_history_exact=em.tolist(),per_history_free=nm.tolist(),max_projection_TV=max(r['TV'] for r in diagnostics),mean_projection_TV=float(np.mean([r['TV'] for r in diagnostics])),max_marginal_residual=max(r['marginal_residual'] for r in diagnostics),max_log_marginal_residual=max(r['log_marginal_residual'] for r in diagnostics),unconverged_query_states=sum(not r['converged'] and not r['zero_K'] for r in diagnostics),max_cycles=max(r['cycles'] for r in diagnostics),zero_K_max_TV=max((r['TV'] for r in diagnostics if r['zero_K']),default=0.),seconds=time.perf_counter()-start,scope='Free potentials depend on full state and candidate world; optimistic capacity oracle. IPF optimizes action agreement, not history recovery. Nonconverged fits cannot establish a representation limit.')
 rt.dump(path,result);print(json.dumps(result),flush=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');a=ap.parse_args();torch.set_num_threads(1)
 fixtures=fixture_identity()
 if not a.pilot:
  preflight=json.loads((OUT/'preflight_cost.json').read_text())
  if max(preflight['projected_total_minutes_fit_count'],preflight['projected_total_minutes_query_weighted'])>90:
   rt.dump(OUT/'manifest.json',dict(status='REDUCED_VERSION_REQUIRED',label=LABEL,preflight=preflight));return
  order={1551931:0,1550932:1}
  fixtures=sorted(fixtures,key=lambda r:(order.get(r['seed'],2),r['seed']))
 # Known member of the exponential family must be recovered by saved potentials.
 h=np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]);base=np.array([.1,.2,.3,.4]);target=base+np.array([.3,.4,-.1,.2]);target-=logsum(target)
 for second in (False,True):
  control=fit(target,base,h,second=second)
  if control['TV']>1e-8:raise RuntimeError('Free-potential family CPU control failed')
 rt.dump(OUT/'cpu_check.json',dict(status='PASS',known_family_control=True,second_phi_conditioning='h_j,m1 only'))
 source=hashlib.sha256((rt.ROOT/'scripts/phase4_free_history_projection.py').read_bytes()).hexdigest()
 db=sqlite3.connect(OUT/f'fits_{source[:16]}.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL');db.execute('CREATE TABLE IF NOT EXISTS fits(id TEXT PRIMARY KEY,arrays BLOB,metrics TEXT)');db.commit()
 rt.dump(OUT/'manifest.json',dict(status='RUNNING',label=LABEL,CPU_only=True,projection_source_sha256=source,training_changed=False))
 try:
  for row in (fixtures[:1] if a.pilot else fixtures):
   for kind in ('runout_phi','second_runout_phi'):one_world(row,db,kind,a.pilot)
  rt.dump(OUT/'manifest.json',dict(status='PILOT_COMPLETE' if a.pilot else 'COMPLETE',label=LABEL,CPU_only=True,training_changed=False))
  if not a.pilot:write_report()
 except BaseException as e:rt.dump(OUT/'manifest.json',dict(status='FAILED',label=LABEL,error=str(e)));raise
 finally:db.close()

def write_report():
 rows=[json.loads(p.read_text()) for p in sorted((OUT/'worlds').glob('*.json'))]
 rt.dump(OUT/'summary.json',dict(label=LABEL,rows=rows))
 grouped={}
 for row in rows:grouped.setdefault(row['seed'],{})[row['family']]=row
 text=['# Free-projection recovery — diagnostic, outside original design','',
       'CPU only. Earlier eight fixtures differ from the eight original156 seen worlds. The earlier set uses dataset seeds107316(J2)/107317(J3), zero-based dataset indices1–4 each. The current worlds are1550931–1550934 and1551931–1551934, allJ3. Four identical156-week histories per world and the same joint K/consumption grid, prior and hidden-stock integration are used for all rows. No GPU run or decoder weights are changed.','',
       '| Seed | Exact mean K | Free G(m1)+phi displacement | Free G(m1,m2)+phi displacement | Network400 displacement |','|---|---:|---:|---:|---:|']
 for seed,data in sorted(grouped.items()):
  a,b=data['runout_phi'],data['second_runout_phi']
  text.append(f"| {seed} | {a['exact_posterior_mean_K']:.6f} | {a['free_signed_displacement']:+.8f} | {b['free_signed_displacement']:+.8f} | {a['network400_signed_displacement']:+.6f} |")
 text+=['','Exact displacement relative to itself is zero. Per-history values, RMS displacement, action TVs, convergence residuals and cycle limits are in world JSONs.','',
        'The saved SQLite database stores every fitted state and the G/phi feature tables and logit potentials; their induced probabilities are reconstructed and checked before likelihood scoring. Every candidate K/consumption is fitted separately to exact action targets. G(m1,m2) retains phi(hj,m1), rather than silently allowing phi to depend onm2. K0 has zero coupling.','',
        'This is a permissive state-specific oracle capacity test. Small recovery displacement is constructive evidence that this fitted policy family can reproduce recovery on these histories. It does not prove an amortized conditioning network can predict those potentials. Conversely a failed recovery does not certify a representation lower bound: IPF may reach its cycle limit, and it optimizes action agreement rather than the downstream likelihood. Residuals and nonconvergence must be considered before assigning a cause.']
 (OUT/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
if __name__=='__main__':main()

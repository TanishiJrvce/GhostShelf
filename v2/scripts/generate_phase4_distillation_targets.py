"""CPU-only32-world G+phi target generation, full parameter/state/price grid.

No evaluation worlds. Each fit is durably recorded, accepted or rejected.
Pilot fits K0 and K2 at middle usage in a median-size training world, then
reports a full-workload projection before the build can be launched.
"""
import argparse,hashlib,io,json,sqlite3,time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_stream_pool import paths_for
from build_phase4_full_history_cache import cache_path
from phase4_projection_gauge import canonical,quality
from phase4_free_history_projection import fit
from diagnose_phase4_free_projection_recovery import teacher
from phase4_menu_economics import local_economics
from phase4_io import save_torch
from phase4_basket import take_world

OUT=rt.OUT/'projection_distillation';SEED=20261210
def selection():
 destination=OUT/'target_worlds.json'
 if destination.exists():return json.loads(destination.read_text())
 excluded=set(range(1550931,1550935))|set(range(1551931,1551935))
 for path in (rt.OUT/'extended_runout_history/selection').glob('step_*.json'):
  excluded.update(r['seed'] for r in json.loads(path.read_text()).get('worlds',[]))
 rng=np.random.default_rng(SEED);rows=[]
 for i in rng.permutation(128):
  window=paths_for(3)[int(i)];meta=json.loads(window.with_name('manifest.json').read_text());seed=meta['spec']['seed']
  if seed in excluded:continue
  full,_=cache_path(window)
  if not full.exists():raise FileNotFoundError(full)
  g=torch.load(full,weights_only=True,map_location='cpu');w=g['records'][0]['world'];states=int(torch.prod((w['context'][0,:,5]*2+1).long()))
  rows.append(dict(seed=seed,path=str(full),path_sha256=hashlib.sha256(full.read_bytes()).hexdigest(),candidates=len(g['records']),states_per_candidate=3*states,consumption_grid=g['coordinates'][0],K_grid=g['coordinates'][1]))
  if len(rows)==32:break
 if len(rows)!=32 or len({r['seed'] for r in rows})!=32:raise RuntimeError('Need32 distinct training worlds')
 result=dict(status='FIXED_BEFORE_FIT',seed=SEED,worlds=rows,excluded_seeds=sorted(excluded),selection_rule='First32 eligible worlds of fixed random permutation; no target residuals inspected',state_support='ALL declared stock states x all3 price regimes for EVERY K/consumption candidate',target_gauge='G(largest feasible minimum)=0; each phi centred over distinct feasible own covers conditional on minimum',positive_K_quality=dict(max_absolute_marginal_residual=1e-8,max_log_marginal_residual=1e-5,cycle_limit=1000),zero_K_quality='exact zero potentials; independent baseline versus reference TV<=1e-6; no IPF iteration')
 rt.dump(destination,result);return result

def connection():
 db=sqlite3.connect(OUT/'targets.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL')
 db.execute('CREATE TABLE IF NOT EXISTS targets(id TEXT PRIMARY KEY,seed INTEGER,candidate INTEGER,price INTEGER,stock INTEGER,accepted INTEGER,metrics TEXT,payload BLOB)');db.commit();return db

def load_group(world):
 raw=torch.load(world['path'],weights_only=True,map_location='cpu')
 return dict(records=[dict(world=r['world']) for r in raw['records']],coordinates=raw['coordinates'])

def baselines(record):
 w=record['world'];inventory=record['inventory'];actions=record['actions'];count=len(inventory);rows=[]
 expanded=take_world(w,torch.zeros(count,dtype=torch.long))
 for price in range(3):
  local=local_economics(expanded,inventory.float(),torch.full((count,),price,dtype=torch.long))
  base=sum(local['base_q'][:,item,actions[:,item]].numpy() for item in range(3))
  base+=float(w['shared'][0])*(actions>0).any(-1).numpy()[None];rows.append(-base/float(w['sigma'][0]))
 cover=(inventory.numpy()[:,None,:]+record['physical_quantities'].numpy()[None])/w['context'][0,:,4].numpy()[None,None,:]
 return rows,cover

def generate_candidate(db,world,index,group=None):
 g=load_group(world) if group is None else group;tick=time.perf_counter();r=teacher(g['records'][index]);mworld=r['world'];j=3
 usage=g['coordinates'][0][index//len(g['coordinates'][1])];k=g['coordinates'][1][index%len(g['coordinates'][1])]
 candidatefile=OUT/'candidates'/f'{world["seed"]}_{index}.pt'
 if not candidatefile.exists():save_torch(candidatefile,dict(world=mworld,inventory=r['inventory'],seed=world['seed'],candidate=index,K=k,usage=usage))
 actions=r['actions'];physical=r['physical_quantities'].numpy();fit_seconds=0.;new=0
 base_tables,covers=baselines(r)
 for price in range(3):
  for state,stock in enumerate(r['inventory']):
   key=f'{world["seed"]}:{index}:{price}:{state}'
   if db.execute('SELECT1 FROM targets WHERE id=?'.replace('SELECT1','SELECT 1'),(key,)).fetchone():continue
   t=time.perf_counter();target=r['teacher_logs'][price,state].numpy();valid=np.flatnonzero(np.isfinite(target))
   base=base_tables[price][state];cover=covers[state]
   result=fit(target[valid],base[valid],cover[valid],zero_K=k==0)
   accepted=(result['TV']<=1e-6) if k==0 else quality(result)
   metrics={name:result[name] for name in ('TV','cycles','marginal_residual','log_marginal_residual','converged','zero_K')}
   metrics.update(K=k,usage=usage,reason='accepted' if accepted else 'target_residual_quality_rejection')
   payload=None
   if accepted:
    gauge=canonical(result,base[valid]);metrics['gauge_max_logprob_change']=gauge['max_log_probability_change']
    arrays=dict(G=gauge['G'],minimums=result['features'][0]['values'][:,0],stock=stock.numpy())
    for item in range(j):arrays[f'phi{item}']=gauge['phi'][item];arrays[f'phi_values{item}']=result['features'][item+1]['values']
    stream=io.BytesIO();np.savez_compressed(stream,**arrays);payload=stream.getvalue()
   elif k==0:raise RuntimeError('K0 independent baseline precision failed; not a target to drop silently')
   db.execute('INSERT INTO targets VALUES(?,?,?,?,?,?,?,?)',(key,world['seed'],index,price,state,int(accepted),json.dumps(metrics),payload));db.commit()
   fit_seconds+=time.perf_counter()-t;new+=1
  rt.dump(OUT/'target_progress.json',dict(seed=world['seed'],candidate=index,K=k,usage=usage,price_regimes_done=price+1,candidate_stock_states=len(r['inventory']),completed_fits=db.execute('SELECT count(*) FROM targets').fetchone()[0],accepted=db.execute('SELECT count(*) FROM targets WHERE accepted=1').fetchone()[0],rejected=db.execute('SELECT count(*) FROM targets WHERE accepted=0').fetchone()[0]))
 result=dict(seed=world['seed'],candidate=index,K=k,usage=usage,states=world['states_per_candidate'],new_states=new,seconds=time.perf_counter()-tick,fit_seconds=fit_seconds)
 rt.dump(OUT/'candidate_reports'/f'{world["seed"]}_{index}.json',result);return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['pilot','build'],required=True);a=ap.parse_args()
 torch.set_num_threads(1);spec=selection();worlds=spec['worlds'];db=connection();start=time.perf_counter()
 rt.dump(OUT/'targets_manifest.json',dict(status='RUNNING',stage=a.stage,worlds=32,CPU_only=True,gauge_quality_fixed=True))
 try:
  if a.stage=='pilot':
   world=sorted(worlds,key=lambda r:r['states_per_candidate']*r['candidates'])[len(worlds)//2]
   offset=0;reports=[];group=load_group(world)
   # Verify batched physics on representative empty/middle/full stock states.
   reference=teacher(group['records'][offset+world['K_grid'].index(2.)]);batch,_=baselines(reference);error=0.
   for price in range(3):
    for state in (0,len(reference['inventory'])//2,len(reference['inventory'])-1):
     local=local_economics(reference['world'],reference['inventory'][state][None].float(),torch.tensor([price]));actions=reference['actions']
     old=sum(local['base_q'][0,j,actions[:,j]].numpy() for j in range(3));old+=2.*(actions>0).any(-1).numpy();old=-old/float(reference['world']['sigma'][0])
     error=max(error,float(abs(old-batch[price][state]).max()))
   if error>1e-12:raise RuntimeError(f'Batched baseline precision changed: {error}')
   for kindex in (0,world['K_grid'].index(2.)):
    reports.append(generate_candidate(db,world,offset+kindex,group))
   rate=reports[1]['fit_seconds']/max(reports[1]['new_states'],1)
   total_states=sum(w['states_per_candidate']*w['candidates'] for w in worlds)
   # K0 is measured separately; remaining candidate fits use positive-K rate.
   projected=sum(w['states_per_candidate']*(len(w['consumption_grid'])*reports[0]['fit_seconds']/max(reports[0]['new_states'],1)+(w['candidates']-len(w['consumption_grid']))*rate) for w in worlds)
   result=dict(status='PASS',reports=reports,batched_baseline_max_error=error,worlds=32,total_candidate_fits=sum(w['candidates'] for w in worlds),total_state_fits=total_states,positive_K_seconds_per_state=rate,projected_total_minutes=projected/60,scope='Pilot-based estimate; all states and regimes, not history-query states. World loaded once, independent batched baseline verified.',accepted=db.execute('SELECT count(*) FROM targets WHERE accepted=1').fetchone()[0],rejected=db.execute('SELECT count(*) FROM targets WHERE accepted=0').fetchone()[0])
   rt.dump(OUT/'target_generation_preflight.json',result);print(json.dumps(result),flush=True)
  else:
   if not (OUT/'target_generation_preflight.json').exists():raise RuntimeError('Timed CPU generation pilot required')
   for w in worlds:
    group=load_group(w)
    for index in range(w['candidates']):generate_candidate(db,w,index,group)
   rows=[dict(seed=seed,accepted=accepted,count=count) for seed,accepted,count in db.execute('SELECT seed,accepted,count(*) FROM targets GROUP BY seed,accepted')]
   per_candidate=[dict(seed=seed,candidate=candidate,price=price,accepted=accepted,count=count) for seed,candidate,price,accepted,count in db.execute('SELECT seed,candidate,price,accepted,count(*) FROM targets GROUP BY seed,candidate,price,accepted')]
   rt.dump(OUT/'target_quality_report.json',dict(status='COMPLETE',worlds=32,counts=rows,per_candidate_and_price=per_candidate,seconds=time.perf_counter()-start))
  rt.dump(OUT/'targets_manifest.json',dict(status='PILOT_COMPLETE' if a.stage=='pilot' else 'COMPLETE',CPU_only=True,seconds=time.perf_counter()-start))
 except BaseException as e:rt.dump(OUT/'targets_manifest.json',dict(status='FAILED',error=str(e)));raise
 finally:db.close()
if __name__=='__main__':main()

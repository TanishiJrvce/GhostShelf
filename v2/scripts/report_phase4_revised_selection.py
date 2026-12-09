"""CPU-only selection reports and a declared 16-world seen-training diagnostic."""
import json,time,csv,subprocess
import numpy as np
import torch
import phase4_runtime as rt
from phase4_runout_product import RunoutProductPolicy
from phase4_runout_supervision import history_loss,inference_metrics,summarize
from phase4_window_history import score_windows
from phase4_observed_history import query_logs
from train_phase4_extended_runout import cohort
from build_phase4_window_cache import cache_path
from build_phase4_window_cache_two import cache_path as cache_path_two

OUT=rt.OUT/'runout_history_v2'

def biases(rows):
    result={}
    for j in (2,3):
        values=[r['signed_neural_minus_exact'][1] for r in rows if r['products']==j]
        if values:result[str(j)]=dict(min=min(values),max=max(values),positive=sum(v>0 for v in values),negative=sum(v<0 for v in values),mean=float(np.mean(values)))
    canary=next((r for r in rows if r['seed']==1740946),None)
    if canary:result['canary_bias']=canary['signed_neural_minus_exact'][1]
    return result

@torch.no_grad()
def report(step):
    s=json.loads((OUT/f'selection/step_{step:06d}.json').read_text())
    baseline=json.loads((rt.OUT/'extended_runout_history/selection/step_000200.json').read_text())
    folder=OUT/'reports'/f'step_{step:06d}';folder.mkdir(parents=True,exist_ok=True)
    report=dict(step=step,selection=s['by_products'],selection_bias=biases(s['worlds']),baseline200=baseline['by_products'],baseline200_bias=biases(baseline['worlds']),primary_gate_passed=s['primary_gate_passed'],final_worlds_used=False)
    rt.dump(folder/'selection_comparison.json',report)
    saved=torch.load(OUT/f'checkpoints/step_{step:06d}.pt',weights_only=True,map_location='cpu')
    actor=RunoutProductPolicy(saved['width']);actor.load_state_dict(saved['state_dict'])
    seeds={2:{},3:{}}
    for line in (OUT/'training_losses.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['step']>step:continue
        j=row['history_products']
        for seed in row.get('history_diagnostics',{}).get('history_seeds',[row['history_seed']]):seeds[j][seed]=True
    rows=[];scopes=[]
    for j in (2,3):
        # Fixed deterministic subset, explicitly reported; not an independent recovery gate.
        for seed in sorted(seeds[j])[:16]:
            p,_=(cache_path if j==3 else cache_path_two)(seed)
            if p.exists():
                g=torch.load(p,weights_only=True,map_location='cpu');e=[];n=[]
                for r in g['records']:
                    e.append(r['exact'][52][0])
                    n.append(score_windows(query_logs(actor,r['world'],r['plan'],'cpu',32),r['plan'])[52][0])
                e=torch.stack(e,-1);n=torch.stack(n,-1);scope='52-week stationary windows; correlated windows grouped by world'
            else:
                g=cohort(seed,j,4,'cpu','training_history');_,e,n=history_loss(actor,g,'cpu',chunk=32);scope='156-week original training histories'
            rows.append(inference_metrics(e,n,g));scopes.append(dict(seed=seed,products=j,scope=scope))
    report['seen_training']=dict(scope='Up to16 previously seen worlds per size, deterministic seed order; not final validation; window and selection priors/horizons differ',metrics=summarize(rows) if all(seeds[j] for j in (2,3)) else None,bias=biases(rows),worlds=rows,world_scopes=scopes)
    rt.dump(folder/'complete_report.json',report)
    note=f'\nRevised selection step{step}: primary_pass={s["primary_gate_passed"]}; selection and seen-world diagnostics in results/p4/runout_history_v2/reports/step_{step:06d}/complete_report.json. Compared against original200; final worlds untouched.\n'
    for name in ('ACTIVE_BUILD.md','PHASE4_CHECKPOINT.md'):
        p=rt.ROOT/name;text=p.read_text();first,rest=text.split('\n',1);p.write_text(first+'\n'+note+rest)
    p=rt.OUT/'claims_register.csv'
    with p.open('a',newline='') as stream:csv.writer(stream).writerow([f'P4_revised_{step}','Revised decoder selection and seen-world diagnostic measured.','MEASURED',f'32 selection worlds; up to16 seen worlds per size; primary_pass={s["primary_gate_passed"]}; not final validation',f'runout_history_v2/reports/step_{step:06d}/complete_report.json'])
    subprocess.run(['git','add','--',str(folder),str(OUT/f'checkpoints/step_{step:06d}.pt'),str(OUT/f'selection/step_{step:06d}.json'),str(rt.ROOT/'ACTIVE_BUILD.md'),str(rt.ROOT/'PHASE4_CHECKPOINT.md'),str(p)],check=True)
    subprocess.run(['git','commit','-m',f'Preserve revised step-{step} selection and seen-world metrics'],check=True)
    print(json.dumps(dict(step=step,selection=s['by_products'],bias=report['selection_bias'])),flush=True)

def main():
    torch.set_num_threads(1)
    done=set()
    while True:
        for path in sorted((OUT/'selection').glob('step_*.json')):
            step=int(path.stem.split('_')[-1])
            if step>200 and step not in done and (OUT/f'checkpoints/step_{step:06d}.pt').exists():report(step);done.add(step)
        manifest=OUT/'train_manifest.json'
        if manifest.exists() and json.loads(manifest.read_text()).get('status') in ('FAILED','COMPLETE'):break
        time.sleep(15)

if __name__=='__main__':main()

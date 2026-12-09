"""A1 saved-log plots; no fabricated per-basket original-run losses."""
import json,sys,collections
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/priority_diagnostics';OUT.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(ROOT/'.deps-plot'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    source=ROOT/'results/p4/runout_history_v2/training_losses.jsonl';by_step={}
    for line in source.read_text().splitlines():
        if line.strip():
            r=json.loads(line);by_step[r['step']]=r
    rows=[by_step[k] for k in sorted(by_step)];fig,axes=plt.subplots(4,2,figsize=(12,12),constrained_layout=True);result={}
    for j in (2,3):
        chosen=[r for r in rows if r['history_products']==j]
        for n,key in enumerate(('policy_kl','history','pair_kl','monotonicity')):
            values=[]
            for r in (rows if key!='history' else chosen):
                if key=='history':v=r['history']
                elif key=='monotonicity':
                    if not r.get('response'):continue
                    v=r['response']['positive_trip_response'][j-2]
                else:v=r['policy'][key]
                values.append((r['step'],v))
            ax=axes[n,j-2]
            if values:ax.plot(*zip(*values),'.-',linewidth=.5)
            ax.set(title=(f'{j} products: ' if key in ('history','monotonicity') else 'POOLED 2+3 (not basket-specific): ')+key,xlabel='Revised update',ylabel='Logged loss' if key!='monotonicity' else 'Positive response violation');ax.grid(alpha=.2)
        result[str(j)]=dict(history_updates=len(chosen),history_first=float(chosen[0]['history']),history_last=float(chosen[-1]['history']),
            limitation='Policy/pair fields are averages of BOTH basket sizes, merely aligned here to history-update slots. Original200-400 has no per-step per-basket history/policy series; cannot establish loss competition from this plot. Histories change across updates.')
    fig.savefig(OUT/'A1_losses.png',dpi=150);plt.close(fig)
    result['original']=dict(available_training_checkpoints=[r['step'] for r in json.loads((ROOT/'results/p4/extended_runout_history/history.json').read_text())],limitation='Only selection-cadence training snapshots; policy/pair already pooled across sizes. Cannot reconstruct absent logs.')
    result['could_detect']='History trends on repeated fixed worlds can detect fitting; mixed logs alone cannot identify gradient conflict. Missing per-basket policy logs are not zeros.'
    (OUT/'A1_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':main()

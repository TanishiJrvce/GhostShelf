"""A3 fixed original/revised seen-world losses with identical targets per checkpoint."""
import json,time
from pathlib import Path
import numpy as np
import torch
import phase4_runtime as rt
from train_phase4_extended_runout import cohort,TRAIN_SEED
from phase4_runout_product import RunoutProductPolicy
from phase4_runout_supervision import history_loss,inference_metrics
from phase4_window_history import window_loss,score_windows
from phase4_observed_history import query_logs
from build_phase4_window_cache import cache_path

OUT=rt.OUT.parent/'priority_diagnostics'
def snapshots():
    folder=rt.OUT/'runout_history_v2/checkpoints'
    latest=max(folder.glob('step_*.pt'),key=lambda p:int(p.stem.split('_')[-1]))
    return [(200,rt.OUT/'extended_runout_history/checkpoints/resume_step_000200.pt'),(275,folder/'step_000275.pt'),(int(latest.stem.split('_')[-1]),latest)]
def actor_at(path):
    s=torch.load(path,weights_only=True,map_location='cpu');a=RunoutProductPolicy(s['width']);a.load_state_dict(s['state_dict']);return a
def revised_seeds():
    seeds=[]
    for line in (rt.OUT/'runout_history_v2/training_losses.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['history_products']==3:
            for seed in r['history_diagnostics']['history_seeds']:
                if seed not in seeds:seeds.append(seed)
    return seeds[:8]
@torch.no_grad()
def main():
    torch.set_num_threads(1);start=time.perf_counter();OUT.mkdir(exist_ok=True,parents=True);rows=[];seen=revised_seeds()
    for step,path in snapshots():
        a=actor_at(path)
        for mode in ('original156','revised52'):
            for index in range(8):
                if mode=='original156':
                    seed=TRAIN_SEED+100000+(index//4)*1000+300+index%4;g=cohort(seed,3,4,'cpu','training_history');h,e,n=history_loss(a,g,'cpu',chunk=32)
                else:
                    seed=seen[index];p,_=cache_path(seed);g=torch.load(p,weights_only=True,map_location='cpu');_,h=window_loss(a,g,'cpu');e=[];n=[]
                    for r in g['records']:
                        e.append(r['exact'][52][0]);n.append(score_windows(query_logs(a,r['world'],r['plan'],'cpu',32),r['plan'])[52][0])
                    e=torch.stack(e,-1);n=torch.stack(n,-1)
                row=inference_metrics(e,n,g);row.update(checkpoint=step,cohort=mode,history_loss=h['history_loss']);rows.append(row)
                (OUT/'A3_progress.json').write_text(json.dumps(dict(checkpoint=step,cohort=mode,worlds_done=len(rows),seconds=time.perf_counter()-start)))
        print(json.dumps(dict(checkpoint=step,worlds_done=len(rows))),flush=True)
    summaries=[]
    for step in sorted({r['checkpoint'] for r in rows}):
        for mode in ('original156','revised52'):
            r=[x for x in rows if x['checkpoint']==step and x['cohort']==mode]
            summaries.append(dict(checkpoint=step,cohort=mode,mean_history_loss=float(np.mean([x['history_loss'] for x in r])),
                mean_K_rms_displacement=float(np.mean([x['rms_displacement'][1] for x in r])),mean_signed_K_bias=float(np.mean([x['signed_neural_minus_exact'][1] for x in r]))))
    report=dict(scope='Eight fixed original156-week worlds and eight first-seen revised52-week worlds; same targets across checkpoints; latest pinned at start',summary=summaries,rows=rows,seconds=time.perf_counter()-start,could_detect='Measures fitting/forgetting on these fixed histories. Does not alone prove representation limits; revised worlds were not seen at200.')
    (OUT/'A3_seen.json').write_text(json.dumps(report,indent=2));print(json.dumps(summaries),flush=True)
if __name__=='__main__':main()

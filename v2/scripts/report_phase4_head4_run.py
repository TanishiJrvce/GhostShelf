"""Read-only learning-curve report. Never selects or starts a checkpoint."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import prepare_phase4_generalisation as data
from phase4_information_models import model
from phase4_runout_product import RunoutProductPolicy

OUT=data.rt.OUT/'head4_generalisation_30000'


def latency():
    torch.set_num_threads(1);spec=json.loads((data.OUT/'inventory.json').read_text());row=next(r for r in spec['fresh'] if r['products']==3)
    g=torch.load(data.OUT/'policies'/f"fresh_3_{row['seed']}.pt",map_location='cpu',weights_only=True,mmap=True);w=g['records'][4]['world']
    stock=w['context'][:,:,5]/2;price=torch.tensor([1]);state=torch.load(OUT/'checkpoints/step_030000.pt',map_location='cpu',weights_only=True)
    a,_=model('Bhead4');a.load_state_dict(state['state_dict']);old=torch.load(data.rt.OUT/'posterior_kl_history/checkpoints/step_000400.pt',map_location='cpu',weights_only=True)
    b=RunoutProductPolicy(old['width']);b.load_state_dict(old['state_dict']);rows=[]
    with torch.no_grad():
        for name,actor in [('head4_final30000',a),('step400',b)]:
            actor.eval()
            for _ in range(5):actor.distribution(w,stock,price)
            times=[]
            for _ in range(20):
                start=time.perf_counter();actor.distribution(w,stock,price);times.append(time.perf_counter()-start)
            rows.append(dict(model=name,device='CPU',products=3,median_seconds=float(np.median(times)),minimum_seconds=min(times),maximum_seconds=max(times)))
    data.dump(OUT/'decoder_latency.json',dict(rows=rows,scope='One complete3-product basket distribution; excludes joint-basket enumeration; same synthetic inputs,CPU only; record not selection'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');args=p.parse_args()
    try:
        import ctypes
        api=ctypes.WinDLL('kernel32');api.GetCurrentProcess.restype=ctypes.c_void_p;api.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint];api.SetPriorityClass(api.GetCurrentProcess(),0x40)
    except OSError:pass
    baseline=json.loads((OUT/'evaluations/step400/summary.json').read_text());reports=[]
    for update in (7500,15000,22500,30000):
        path=OUT/f'evaluations/step_{update:06d}/summary.json'
        if path.exists():reports.append((update,json.loads(path.read_text())))
    lines=['# Head4 generalisation learning curve','', 'Monitoring is not selection. The final30000 checkpoint is the sole result. No K recovery or new training is launched by this report. All native/exact probabilities, feasibility masks and potentials are saved in losslessly compressed per-state archives.','', '| Update | TrainingJ3 occupancyTV | FreshJ3 occupancyTV | FreshJ3 world maximum | FreshJ2 occupancyTV |','|:---|---:|---:|---:|---:|']
    for update,report in reports:
        group=report['groups'];lines.append(f"| {update} | {group['training_J3']['occupancy']['mean_TV']:.8f} | {group['fresh_J3']['occupancy']['mean_TV']:.8f} | {group['fresh_J3']['occupancy']['world_max']:.8f} | {group['fresh_J2']['occupancy']['mean_TV']:.8f} |")
    if reports:
        update,report=reports[-1];g=report['groups'];fresh=g['fresh_J3']['occupancy'];guards={measure:g['fresh_J2'][measure]['mean_TV']<=baseline['groups']['fresh_J2'][measure]['mean_TV'] for measure in ('occupancy','uniform')}
        result=dict(step=update,final_result=update==30000,primary_fresh_J3_pass=fresh['mean_TV']<=.02 and fresh['world_max']<=.05,
                    target_gap=fresh['mean_TV']-.01,two_product_guards=guards,training_fresh_gaps={str(j):{measure:g[f'fresh_J{j}'][measure]['mean_TV']-g[f'training_J{j}'][measure]['mean_TV'] for measure in ('occupancy','uniform')} for j in (2,3)},
                    baseline=baseline['groups'],current=g,checkpoint_chosen_by_metrics=False)
        lines += ['', '## Criteria and complete strata','',f"Latest scheduled update:{update}; final result:{update==30000}. Primary freshJ3 pass:{result['primary_fresh_J3_pass']}; target gap:{result['target_gap']:.8f}. Two-product guards:{guards}. All uniform/occupancy,K-bin,tie and per-world results are in result_metrics.json and each evaluation summary."]
        if update==30000:
            previous=dict(reports).get(22500)
            if previous:
                fd=fresh['mean_TV']-previous['groups']['fresh_J3']['occupancy']['mean_TV'];td=g['training_J3']['occupancy']['mean_TV']-previous['groups']['training_J3']['occupancy']['mean_TV']
                pattern='Fresh error still falling: consistent with further updates helping' if fd<0 else 'Fresh did not improve while training improved: consistent with memorisation' if td<0 else 'Both did not improve; if above target, capacity is a candidate explanation'
                result.update(final_quarter_fresh_change=fd,final_quarter_training_change=td,pattern=pattern,interpretation_limit='Point changes on fixed samples; this is a learning-curve pattern, not proof of a unique causal bottleneck')
                lines += ['',f"Final-quarter changes: fresh{fd:+.8f},training{td:+.8f}. {pattern}. These finite point changes do not prove a unique cause."]
            manifest=json.loads((OUT/'manifest.json').read_text());result['distinct_state_coverage']=manifest.get('distinct_state_coverage')
            lines += ['',f"Distinct state coverage:{result['distinct_state_coverage']}",'','Stop after reporting. No K recovery,full-objective training or selection run.']
        data.dump(OUT/'result_metrics.json',result)
    if args.final:
        if not reports or reports[-1][0]!=30000:raise RuntimeError('Final report requires the completed30000 evaluation')
        latency();lines += ['', 'CPU per-decoder timing is in decoder_latency.json; it is diagnostic only.']
    (data.rt.ROOT/'docs/phase4_head4_generalisation_results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(report=str(data.rt.ROOT/'docs/phase4_head4_generalisation_results.md'),evaluations=len(reports),final=args.final)))


if __name__=='__main__':main()

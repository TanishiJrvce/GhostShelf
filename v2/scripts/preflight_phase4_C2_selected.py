"""Evidence-based C2 proposal only. CPU40 is superseded; GPU needs owner approval."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
from phase4_pause_timing import corrected_record

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/p4/head4_generalisation_30000/followup_ABC/C2/additions'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,v):
    path=Path(path);temp=path.with_suffix('.pending');temp.write_text(json.dumps(v,indent=2));temp.replace(path)


def propose():
    history={};sources={};pending=[]
    for j in (2,3):
        p=OUT/f'variance_components_J{j}.json'
        if not p.exists():pending.append(f'J{j} variance components');continue
        v=json.loads(p.read_text());sources[str(j)]=sha(p)
        if v['B']<0 or v['overall_mean_norm']<=0:
            history[str(j)]=None;pending.append(f'J{j} component estimate needs interpretation');continue
        candidates=[]
        for h in (8,16):
            variance=(v['B']+v['W'])/h;error=math.sqrt(variance)/v['overall_mean_norm']
            candidates.append(dict(histories=h,grouping='distinct_worlds',predicted_relative_RMS_error=error))
        history[str(j)]=dict(min(candidates,key=lambda x:x['predicted_relative_RMS_error']),
            B=v['B'],W=v['W'],between_fraction=v['B_over_B_plus_W'],alternatives=candidates)
    pairs={};pair_choice=None
    check=json.loads((OUT/'cpu_check.json').read_text())
    if check['status']!='PASS' or check['pair_state_importance_identity']!='EXACT':raise RuntimeError('Matched-pair integrity check required')
    expected={'small':(14,12),'replacement':(14,8),'additive':(22,16)}
    for name,(logical,distinct) in expected.items():
        files=[OUT/f'pair_time_{name}_{i}.json' for i in range(3)]
        if not all(p.exists() for p in files):pending.append(f'{name} matched measurements');continue
        rows=[corrected_record(p,'C2_grouping_variance') for p in files]
        for r in rows:
            if (r['logical_worlds_per_size'],r['distinct_worlds_per_size'])!=(logical,distinct) or not r['state_draws_retained_between_variants']:raise RuntimeError('Pair comparison changed shared draws/world count')
            if not all(math.isfinite(x) for x in r['loss'].values()):raise RuntimeError('Nonfinite matched-pair measurement')
        pairs[name]=dict(logical_candidates_per_size=logical,distinct_parameter_worlds_per_size=distinct,
            active_CPU_seconds_median=statistics.median(r['seconds'] for r in rows),active_CPU_seconds_max=max(r['seconds'] for r in rows),
            measured_losses=[r['loss'] for r in rows],raw_file_SHA256=[r['raw_file_sha256'] for r in rows])
    if len(pairs)==3:pair_choice='additive'
    result=dict(status='EVIDENCE_READY_GPU_HELD' if not pending else 'WAITING_FOR_MEASUREMENTS',history_settings=history,pair_variant=pair_choice,pair_measurements=pairs,
        history_choice_basis='Minimize large-pool B/W predicted averaging error among8/16 distinct worlds; CPU duration does not choose settings',
        pair_choice_basis='Matched integrity/finite losses verified; additive retains all10 singles with4K+2usage pairs and16 distinct worlds/size. CPU duration diagnostic only.',
        CPU_runtime_cutoff=None,GPU_timing_history_counts=[8,16],GPU_timing_grouping='distinct_worlds',backend='cuda',
        calibration_batches=40,preflight_updates=40,checkpoint=15000,pending=pending,variance_component_SHA256=sources,
        required_before_GPU=['head4 COMPLETE','C1 comparison reported','owner confirms precision path'],
        full_objective_training_authorized=False,CPU40_enabled=False)
    dump(OUT/'gpu_preflight_plan.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('proposal','check','run','all'),default='proposal');a=p.parse_args()
    result=propose();print(json.dumps(result))
    if a.stage!='proposal':print(json.dumps(dict(status='CPU40_SUPERSEDED_GPU_REQUIRED',optimizer_updates=0,reason='Owner requires unshared GPU after head4 and C1 precision confirmation')))


if __name__=='__main__':main()

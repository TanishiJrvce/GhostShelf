"""Continue only after the full first-run timing has been reported."""
import argparse
import json
import time
import numpy as np
import torch
import phase4_runtime as rt
from run_phase4_overfit_sweep import OUT,run,sources
from phase4_overfit_sweep_data import prepare


def plan():
    first=json.loads((OUT/'mse_lr1e-03/result.json').read_text())
    check=json.loads((OUT/'gpu_preflight.json').read_text())
    overhead=max(0.,first['seconds']-2000*first['update_median_seconds'])
    costs={'mse':first['seconds']}
    for mode in ('huber10','policy_kl'):
        costs[mode]=2000*float(np.median(check['timings'][mode]))+overhead
    total=3*sum(costs.values())
    central=[('mse',1e-3),('huber10',1e-3),('policy_kl',1e-3)]
    allcases=central+[(m,3e-3) for m in costs]+[(m,1e-4) for m in costs]
    result=dict(status='FIRST_RUN_TIMING_REPORTED_BEFORE_CONTINUATION',
        first_full_run_seconds=first['seconds'],projected_total_seconds=total,
        projected_total_minutes=total/60,planning_upper_minutes=1.25*total/60,
        estimate='Measured full first squared run; GPU preflight median step costs for other objectives;25% planning margin',
        per_run_estimated_seconds=costs,over_three_hours=total>10800,
        cases=central if total>10800 else allcases,
        first_report_IST='2026-12-10; recorded in owner chat before continuing',
        source=sources(),production_changed=False)
    rt.dump(OUT/'timing_plan.json',result);print(json.dumps(result),flush=True);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('plan','run'),required=True);args=p.parse_args()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    if args.stage=='plan':plan();return
    design=json.loads((OUT/'timing_plan.json').read_text())
    if design['status']!='FIRST_RUN_TIMING_REPORTED_BEFORE_CONTINUATION' or design['source']!=sources():
        raise RuntimeError('Current first-run timing plan required')
    raw=prepare();start=time.perf_counter();completed=[]
    manifest=dict(status='RUNNING',completed=completed,planned=design['cases'],production_changed=False)
    try:
        for mode,lr in design['cases']:
            name=f'{mode}_lr{lr:.0e}';folder=OUT/name
            manifest['current']=name;rt.dump(OUT/'sweep_manifest.json',manifest)
            result=folder/'result.json'
            if result.exists():
                old=json.loads(result.read_text())
                if old['status']!='COMPLETE' or old['configuration']['source']!=sources():
                    raise RuntimeError('Existing result has wrong source or is incomplete')
            else:
                if (folder/'configuration.json').exists():
                    raise RuntimeError('Interrupted case exists; preserve its checkpoint rather than silently restart')
                run(mode,lr,'cuda',raw)
            completed.append(name);manifest['completed']=list(completed)
            manifest['seconds']=time.perf_counter()-start;rt.dump(OUT/'sweep_manifest.json',manifest)
            torch.cuda.empty_cache()
        manifest.update(status='COMPLETE',seconds=time.perf_counter()-start)
    except BaseException as error:
        manifest.update(status='FAILED',error=str(error));raise
    finally:rt.dump(OUT/'sweep_manifest.json',manifest)


if __name__=='__main__':main()

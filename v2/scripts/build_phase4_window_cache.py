"""Offline target cache: independent worlds, eight histories, three 52-week windows."""
import argparse
import hashlib
import json
import time
import torch
import phase4_runtime as rt
from phase4_batched_history_targets import window_world
from phase4_history_data import primitive_cache
from phase4_io import save_torch
from run_phase4_sigma_test import peak_memory_mb

OUT = rt.OUT/'window_history'
DATA = rt.DATA/'history_windows_v2'
BASE_SEED = 3540631


def sources():
    names = ('phase4_window_history.py','phase4_batched_history_targets.py',
             'phase4_history_data.py','phase4_stationary.py','phase4_observed_history.py',
             'phase4_complete_world.py','phase4_joint.py','phase4_joint_value.py','phase4_menu_economics.py')
    return {n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest() for n in names}


def cache_path(seed, paths=8):
    spec = dict(seed=seed, products=3, base_histories=paths, window_weeks=52,
                K_grid=[x*.5 for x in range(9)], source=sources())
    digest = hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    return DATA/digest/'data.pt', spec


def load_window(index, refresh=0):
    path,_ = cache_path(BASE_SEED+refresh*10000+index)
    if not path.exists():
        raise FileNotFoundError('Required precomputed history world is absent: '+str(path))
    return torch.load(path,map_location='cpu',weights_only=True)


def build_one(seed, device, batch=2):
    path,spec = cache_path(seed)
    if path.exists():
        check = json.loads(path.with_name('manifest.json').read_text())
        if check['status']!='COMPLETE' or check['spec']!=spec:
            raise RuntimeError('Incomplete or mismatched exact-target cache.')
        return path
    start = time.perf_counter()
    group = window_world(seed, device, 8, batch)
    save_torch(path,primitive_cache(group))
    rt.dump(path.with_name('manifest.json'),dict(status='COMPLETE',spec=spec,seconds=time.perf_counter()-start,
                exact_targets_cached=True,base_histories=8,correlated_windows=24))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage',choices=['cpu','probe','build'],required=True)
    ap.add_argument('--worlds',type=int,default=128)
    ap.add_argument('--refresh',type=int,default=0)
    ap.add_argument('--candidate-batch',type=int,default=2)
    ap.add_argument('--device',choices=['cpu','cuda'])
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    device = args.device or ('cpu' if args.stage=='cpu' else 'cuda')
    if args.stage=='cpu' and device!='cpu':
        raise ValueError('CPU dry run must use CPU.')
    if device=='cuda' or args.stage=='build':
        cpu = json.loads((OUT/'cache_cpu.json').read_text())
        if cpu['status']!='PASS' or cpu['source']!=sources():
            raise RuntimeError('Pass the current production-cache CPU workload first.')
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
    if args.stage=='build' and device=='cuda':
        probe=json.loads((OUT/'cache_probe.json').read_text())
        if probe['status']!='PASS' or probe['source']!=sources():
            raise RuntimeError('Measure the current GPU cache workload first.')
    count = args.worlds if args.stage=='build' else 1
    start = time.perf_counter()
    manifest = dict(status='RUNNING',stage=args.stage,device=device,refresh=args.refresh,worlds_total=count,worlds_done=0,source=sources())
    destination = OUT/('cache_'+args.stage+'.json')
    rt.dump(destination,manifest)
    try:
        for index in range(count):
            # Probe uses its own world, so actual GPU target generation is measured.
            seed = BASE_SEED+args.refresh*10000+index+(9000 if args.stage=='probe' else 0)
            path = build_one(seed,device,args.candidate_batch)
            manifest.update(worlds_done=index+1,last_cache=str(path.relative_to(rt.ROOT)),seconds=time.perf_counter()-start)
            rt.dump(destination,manifest)
            print(json.dumps(dict(worlds_done=index+1,worlds_total=count,seconds=manifest['seconds'])),flush=True)
        manifest.update(status='COMPLETE' if args.stage=='build' else 'PASS',peak_cpu_mb=peak_memory_mb())
        if device=='cuda':
            manifest['peak_gpu_mb']=torch.cuda.max_memory_allocated()/1024**2
    except BaseException as error:
        manifest.update(status='FAILED',error=str(error))
        raise
    finally:
        rt.dump(destination,manifest)


if __name__=='__main__':
    main()

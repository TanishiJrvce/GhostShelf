"""Build Phase 3 model-free estimates with clustered bootstrap and the V7 gate."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime,timezone
from pathlib import Path
import phase3_data as data
from phase2_data import ROOT,literal,dump
from phase2_runtime import peak_mb

BUNDLED=Path('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1207-868-0_26.1207.868.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe')


def now():return datetime.now(timezone.utc).isoformat()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--bootstrap-reps',type=int,default=399,help='399 gives about ten order statistics per 2.5% bootstrap tail.')
    parser.add_argument('--seed',type=int,default=17031)
    args=parser.parse_args()
    if args.bootstrap_reps<1:parser.error('Bootstrap repetitions must be positive.')
    data.OUT.mkdir(parents=True,exist_ok=True);data.WORK.mkdir(parents=True,exist_ok=True)
    manifest=dict(status='RUNNING',phase=3,started_utc=now(),device='CPU',bootstrap_repetitions=args.bootstrap_reps,
        seed=args.seed,stages=[],code_sha256={})
    for p in sorted((ROOT/'scripts').glob('*phase3*.py'))+sorted((ROOT/'tests').glob('test_phase3*.py')):
        manifest['code_sha256'][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    inputs=[ROOT/'results/p2/run_manifest.json',ROOT/'results/p2/frozen_menu.json']+list(sorted(data.P2.glob('*.parquet')))+[
        ROOT/'data/lines/restart'/m/'verified.parquet' for m in ('iowa','online_retail_ii','austin','amazon')]
    manifest['inputs']=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in inputs]
    fingerprint=hashlib.sha256(json.dumps(dict(inputs=manifest['inputs'],code=hashlib.sha256((ROOT/'scripts/phase3_data.py').read_bytes()).hexdigest()),sort_keys=True).encode()).hexdigest()
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def journal():dump(data.OUT/'run_manifest.json',manifest)
    def step(name,fn):
        stage=dict(name=name,status='RUNNING',started_utc=now());manifest['stages'].append(stage);journal()
        print(now(),name,flush=True);start=time.perf_counter();result=fn()
        stage.update(status='PASS',seconds=round(time.perf_counter()-start,3),parent_peak_working_set_mb=peak_mb());journal();return result
    def dry_run():
        logs=[]
        for exe,pattern in ((sys.executable,'test_phase3_data.py'),(str(BUNDLED),'test_phase3_stats.py'),
            (sys.executable,'test_phase3_retail_data.py'),(str(BUNDLED),'test_phase3_retail_stats.py')):
            p=subprocess.run([exe,'-m','unittest','discover','-s',str(ROOT/'tests'),'-p',pattern,'-v'],
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env)
            logs.append(p.stdout);(data.OUT/'cpu_dry_run.txt').write_text('\n'.join(logs),encoding='utf-8')
            if p.returncode:raise RuntimeError('CPU dry run failed; see cpu_dry_run.txt')
    def estimate():
        with (data.OUT/'estimation_log.txt').open('w',encoding='utf-8') as log:
            process=subprocess.Popen([str(BUNDLED),str(ROOT/'scripts/phase3_estimate.py'),str(data.OUT),
                '--bootstrap-reps',str(args.bootstrap_reps),'--seed',str(args.seed)],env=env,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',bufsize=1)
            for line in process.stdout:log.write(line);log.flush();print(line.rstrip(),flush=True)
            if process.wait():raise RuntimeError('Estimation failed; see estimation_log.txt')
    journal();db=None
    try:
        step('Representative CPU dry run and full fixture estimator',dry_run)
        db=data.connect(data.OUT/'build.duckdb',data.OUT/'spill');data.inputs(db)
        cache=data.OUT/'input_cache.json'
        required=['buyer_clusters.csv','histograms.csv','usage_iowa.csv','usage_online_retail_ii.csv','season_iowa.csv','season_online_retail_ii.csv',
            'post_iowa.csv','post_online_retail_ii.csv','switch_observations.csv','event_candidates.csv','bunching_designs.json']
        reused=args.resume and cache.exists() and json.loads(cache.read_text()).get('fingerprint')==fingerprint and all((data.OUT/p).exists() for p in required)
        if not reused:
            step('Prepare sufficient statistics from frozen measurement',lambda:data.build(db))
            dump(cache,dict(fingerprint=fingerprint,created_utc=now()))
        manifest['reused_sufficient_statistics']=reused
        from phase3_retail import prepare,compile_contrasts
        validation=data.OUT/'retail_validation_v3';validation.mkdir(exist_ok=True)
        learner=ROOT/'scripts/phase2_menu.py'
        retail_fingerprint=hashlib.sha256((fingerprint+''.join(manifest['code_sha256'][str(p.relative_to(ROOT))]
            for p in (ROOT/'scripts/phase3_retail.py',ROOT/'scripts/phase3_retail_train.py'))+hashlib.sha256(learner.read_bytes()).hexdigest()).encode()).hexdigest()
        retail_cache=validation/'input_cache.json'
        reused_retail=args.resume and retail_cache.exists() and json.loads(retail_cache.read_text()).get('fingerprint')==retail_fingerprint
        reused_retail=reused_retail and all((validation/p).exists() for p in ('contrasts.csv','actual_pairs.csv','placebo_pairs.csv','price_validation_by_buyer.csv','source_counts_by_buyer.csv'))
        if not reused_retail:
            step('Prepare independent registered-buyer folds',lambda:prepare(db,validation))
            db.close();db=None
            step('Fit menus without evaluation buyers',lambda:subprocess.run([str(BUNDLED),str(ROOT/'scripts/phase3_retail_train.py'),str(validation)],check=True,env=env))
            db=data.connect(data.OUT/'build.duckdb',data.OUT/'spill')
            step('Compile genuine menu changes and pre-activation placebos',lambda:compile_contrasts(db,validation))
            dump(retail_cache,dict(fingerprint=retail_fingerprint,learner_sha256=hashlib.sha256(learner.read_bytes()).hexdigest(),created_utc=now()))
        manifest['reused_independent_retail_measurement']=reused_retail
        db.close();db=None
        step('Buyer-bootstrap bunching, horizons and inventory estimates',estimate)
        step('Write target tables, figures and Phase 3 report',lambda:subprocess.run([str(BUNDLED),str(ROOT/'scripts/phase3_report.py'),str(data.OUT),str(ROOT)],check=True,env=env))
        gate=json.loads((data.OUT/'placebo_gate.json').read_text())
        manifest.update(status='PASS' if gate['passed'] else 'BUILT_PLACEBO_GATE_FAILED',build_status='COMPLETE',
            placebo_gate_passed=gate['passed'],finished_utc=now())
        journal();print(manifest['status'],flush=True)
        return 0 if gate['passed'] else 2
    except BaseException as error:
        manifest.update(status='FAILED',error=str(error),traceback=traceback.format_exc(),finished_utc=now());journal();raise
    finally:
        if db is not None:db.close()


if __name__=='__main__':raise SystemExit(main())

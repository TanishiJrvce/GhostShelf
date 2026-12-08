"""Simulation-only Phase 4 decoder build; CPU checks precede every GPU stage."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime,timezone
import phase4_runtime as runtime


def now():return datetime.now(timezone.utc).isoformat()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=('reference','single','single_calibrate','basket','basket_refit','finalize','all'),default='all')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--single-epochs',type=int,default=150)
    parser.add_argument('--single-settings',type=int,default=4096);parser.add_argument('--basket-steps',type=int,default=6000)
    args=parser.parse_args();runtime.OUT.mkdir(parents=True,exist_ok=True);runtime.require_phase3()
    previous=runtime.OUT/'run_manifest.json'
    if previous.exists():
        saved=json.loads(previous.read_text());stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
        runtime.dump(runtime.OUT/'run_history'/(stamp+'_'+saved['status']+'.json'),saved)
    manifest=dict(status='RUNNING',phase=4,started_utc=now(),requested_stage=args.stage,real_purchase_rows_used=0,stages=[],code_sha256={})
    for p in sorted((runtime.ROOT/'scripts').glob('*phase4*.py'))+sorted((runtime.ROOT/'tests').glob('test_phase4*.py')):
        manifest['code_sha256'][str(p.relative_to(runtime.ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    def journal():runtime.dump(runtime.OUT/'run_manifest.json',manifest)
    def step(name,fn):
        stage=dict(name=name,status='RUNNING',started_utc=now());manifest['stages'].append(stage);journal()
        print(now(),name,flush=True);start=time.perf_counter();result=fn();stage.update(status='PASS',seconds=time.perf_counter()-start);journal();return result
    def cpu_tests():
        env=os.environ.copy();env['PYTHONPATH']=str(runtime.ROOT/'.deps-phase4')+os.pathsep+str(runtime.ROOT/'scripts')
        logs=[]
        for pattern in ('test_phase4_exact.py','test_phase4_tensor.py','test_phase4_basket.py'):
            result=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(runtime.ROOT/'tests'),'-p',pattern,'-v'],env=env,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            logs.append(result.stdout);(runtime.OUT/'cpu_dry_run.txt').write_text('\n'.join(logs),encoding='utf-8')
            if result.returncode:raise RuntimeError('Phase 4 CPU dry run failed; see cpu_dry_run.txt')
    journal()
    try:
        step('Exact CPU parity and gradient checks',cpu_tests)
        def theory():
            from phase4_theory import check
            result=check();runtime.dump(runtime.OUT/'reference_theory.json',result)
            if result['status']!='PASS':raise RuntimeError('Exact reference did not reproduce the theory cases.')
        step('Reference economic behavior checks',theory)
        if args.stage in ('single','all'):
            from phase4_train_single import train
            if not (args.resume and (runtime.OUT/'single_decoder.pt').exists() and (runtime.OUT/'single_v1.json').exists() and json.loads((runtime.OUT/'single_v1.json').read_text())['status']=='PASS'):
                step('Train the single-product neural warm start',lambda:train(args.single_epochs,args.single_settings,args.resume,defer_gate=True))
        if args.stage in ('single','single_calibrate','all'):
            from phase4_calibrate_single import calibrate
            if not (args.resume and (runtime.OUT/'single_v1.json').exists() and json.loads((runtime.OUT/'single_v1.json').read_text())['status']=='PASS'):
                step('Calibrate refinement depth on validation settings',calibrate)
        if args.stage in ('basket','basket_refit','all'):
            from phase4_train_basket import train
            if not (args.stage=='all' and args.resume and (runtime.OUT/'basket_decoder.pt').exists() and (runtime.OUT/'basket_v1.json').exists() and json.loads((runtime.OUT/'basket_v1.json').read_text())['status']=='PASS'):
                step('Train and validate whole-trip maximum-entropy RL',lambda:train(args.basket_steps,args.resume,args.stage in ('basket_refit','all')))
        if args.stage in ('finalize','all'):
            from phase4_sequences import validate
            step('Validate held-out purchase sequences',validate)
            from phase4_freeze import freeze
            step('Freeze validated decoder and write report',freeze)
        complete=args.stage in ('finalize','all')
        manifest.update(status='REFERENCE_PASS' if args.stage=='reference' else 'SINGLE_V1_PASS' if args.stage in ('single','single_calibrate') else 'BASKET_V1_PASS' if args.stage in ('basket','basket_refit') else 'PASS_VALIDATED_DOMAIN',finished_utc=now())
        if complete:
            raw_passed=json.loads((runtime.OUT/'basket_v1.json').read_text())['raw_actor']['passed']
            manifest.update(scalable_actor_v1_passed=raw_passed,limitation='Hybrid decoder validated and frozen for single products and small baskets. Accuracy for larger baskets is not established.')
        journal();print(manifest['status'],flush=True)
    except BaseException as error:
        manifest.update(status='FAILED',error=str(error),traceback=traceback.format_exc(),finished_utc=now());journal();raise


if __name__=='__main__':main()

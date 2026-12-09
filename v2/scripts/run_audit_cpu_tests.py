"""Rerun existing phase fixtures without replacing production reports."""
import argparse,json,os,re,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/audit_p0_p4/tests'
BUNDLED=Path('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1207-868-0_26.1207.868.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase4',action='store_true');args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.phase4:jobs=[(Path(sys.executable),'test_phase4*.py')]
    else:
        jobs=[(Path(sys.executable),p) for p in ('test_phase0_restart.py','test_phase1.py','test_phase2_data.py','test_phase3_data.py','test_phase3_retail_data.py')]
        jobs.extend((BUNDLED,p) for p in ('test_phase2_menu.py','test_phase3_stats.py','test_phase3_retail_stats.py'))
    results=[]
    for executable,pattern in jobs:
        start=time.perf_counter();env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'scripts')
        result=subprocess.run([str(executable),'-m','unittest','discover','-s',str(ROOT/'tests'),'-p',pattern,'-v'],env=env,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        name=pattern.replace('*','all').replace('.py','');(OUT/(name+'.txt')).write_text(result.stdout,encoding='utf-8')
        count=re.findall(r'Ran (\d+) tests?',result.stdout)
        row=dict(pattern=pattern,runtime=str(executable),exit_code=result.returncode,tests=int(count[-1]) if count else None,seconds=time.perf_counter()-start)
        results.append(row);print(json.dumps(row),flush=True)
    filename='phase4_tests.json' if args.phase4 else 'phase0_3_tests.json'
    (OUT/filename).write_text(json.dumps(dict(status='PASS' if all(r['exit_code']==0 for r in results) else 'FAILED',jobs=results),indent=2),encoding='utf-8')
    if any(r['exit_code'] for r in results):raise RuntimeError('Some existing phase fixtures failed; inspect the audit logs.')


if __name__=='__main__':main()

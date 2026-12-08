"""Single fresh-build entry point. A failed stage leaves a FAILED run manifest.

python v2/scripts/run_phase0.py
python v2/scripts/run_phase0.py --verify-only  # rerun checks/cards/report only
"""
import argparse
import hashlib
import json
import subprocess
import sys
import traceback
from datetime import datetime,timezone

import phase0_restart as audit
import phase0_evidence as evidence
import phase0_packs as packs
import phase0_pack_review as review
import phase0_slope_diagnostics as slopes


def now(): return datetime.now(timezone.utc).isoformat()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Verify and reuse completed raw conversions, then rebuild downstream stages.')
    args=parser.parse_args()
    if args.resume and args.verify_only: parser.error('Choose resume or verify-only, not both.')
    previous_path=audit.OUT/'run_manifest.json'
    previous=json.loads(previous_path.read_text(encoding='utf-8')) if previous_path.exists() else None
    manifest=dict(status='RUNNING',started_utc=now(),mode='verify-only' if args.verify_only else 'full rebuild',
        scope='Fresh Phase 0 only; legacy implementation/results not read',stages=[],code_sha256={},
        python=sys.version,duckdb=audit.duckdb.__version__,device='CPU',memory_limit='2GB',max_threads=2)
    if previous:
        (audit.OUT/'run_manifest.previous.json').write_text(json.dumps(previous,indent=2),encoding='utf-8')
    if args.resume:
        manifest['mode']='resume; validated raw conversions reused'
        manifest['previous_run_status']=previous['status'] if previous else 'NO_PRIOR_MANIFEST'
    audit.OUT.mkdir(parents=True,exist_ok=True)
    code=list((audit.ROOT/'scripts').glob('phase0_*.py'))+[audit.ROOT/'scripts/run_phase0.py',audit.ROOT/'tests/test_phase0_restart.py']
    for p in sorted(code):
        manifest['code_sha256'][str(p.relative_to(audit.ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    def save():
        path=audit.OUT/'run_manifest.json'
        tmp=path.with_suffix('.pending')
        tmp.write_text(json.dumps(manifest,indent=2),encoding='utf-8');tmp.replace(path)
    save()
    def tests(dry_run=False):
        command=[sys.executable,'-m','unittest','discover','-s',str(audit.ROOT/'tests'),'-p','test_phase0_restart.py','-v']
        if dry_run: command+=['-k','PipelineFixtureTests','-k','PackTests']
        p=subprocess.run(command,
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        (audit.OUT/('cpu_dry_run.txt' if dry_run else 'test_results.txt')).write_text(p.stdout,encoding='utf-8')
        print(p.stdout,flush=True)
        if p.returncode: raise RuntimeError('Phase 0 output tests failed; see test_results.txt')
    def validate_inventory_reuse():
        rows=audit.read_csv(audit.OUT/'raw_inventory.csv')
        expected={name.lstrip('*').replace('\\','/'):sha for sha,name in
                  (line.split(maxsplit=1) for line in (audit.ROOT/'docs/raw_checksums.txt').read_text().splitlines())}
        observed={r['file'] for r in rows}
        if observed!=set(expected): raise RuntimeError('Saved inventory does not cover exactly the checksum manifest.')
        for name in sorted(observed):
            with (audit.RAW/name).open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
            if actual!=expected[name] or any(r['sha256']!=actual for r in rows if r['file']==name):
                raise RuntimeError('Raw input changed: '+name)
        db=audit.connect()
        try:
            for r in rows:
                path=audit.ROOT/r['interim']
                n=db.execute('SELECT count(*) FROM read_parquet('+audit.lit(path)+')').fetchone()[0]
                if n!=int(r['rows']): raise RuntimeError('Incomplete faithful conversion: '+str(path))
        finally: db.close()
        audit.log('Raw hashes and all saved conversion row counts verified; conversion reused.')
    work=[('CPU dry run',lambda:tests(True)),('inventory reuse validation' if args.resume else 'inventory',validate_inventory_reuse if args.resume else audit.inventory),('profiles',audit.profile),('verified lines',audit.lines),
        ('plan facts',audit.facts),('lead evidence',evidence.main),('pack candidates',packs.main),
        ('title review',review.main),('slope definitions',slopes.main),('data cards',audit.cards),('tests',tests)]
    try:
        for name,fn in work:
            if args.verify_only and name not in ('CPU dry run','data cards','tests'): continue
            stage=dict(name=name,status='RUNNING',started_utc=now());manifest['stages'].append(stage);save()
            audit.log('RUN '+name)
            fn()
            stage.update(status='PASS',finished_utc=now());save()
        from phase0_report import report
        report()
        manifest.update(status='PASS_WITH_DOCUMENTED_UNCONFIRMED_FACTS',finished_utc=now())
        save()
    except BaseException as exc:
        if manifest['stages'] and manifest['stages'][-1]['status']=='RUNNING': manifest['stages'][-1]['status']='FAILED'
        manifest.update(status='FAILED',finished_utc=now(),error=str(exc),traceback=traceback.format_exc())
        save()
        raise


if __name__=='__main__':main()

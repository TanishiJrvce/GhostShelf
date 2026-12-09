"""Build Phase 1: python v2/scripts/run_phase1.py [--exhibit X1]. CPU only."""
import argparse
import hashlib
import html
import importlib
import json
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime,timezone
from pathlib import Path

import phase1_core as core

ROOT=core.ROOT
MODULES=['phase1_price_exhibits','phase1_order_exhibits','phase1_threshold_exhibits','phase1_consumer_exhibits']
BUNDLED_PYTHON=Path('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1207-868-0_26.1207.868.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe')


def now():return datetime.now(timezone.utc).isoformat()


def signature():
    paths=[ROOT/'results/p0/restart/run_manifest.json',ROOT/'results/p0/restart/amazon_pack_families_audited.csv',
        ROOT/'data/interim/restart/amazon/survey.parquet',ROOT/'data/interim/restart/austin/austin_po_2021plus_raw.parquet']
    paths += [core.P0/m/'verified.parquet' for m in ('iowa','online_retail_ii','amazon','austin')]
    entries=[(str(p.relative_to(ROOT)),p.stat().st_size,p.stat().st_mtime_ns) for p in paths]
    entries.append(('core_code',hashlib.sha256((ROOT/'scripts/phase1_core.py').read_bytes()).hexdigest()))
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest(),entries


def render_figures(folder):
    if not BUNDLED_PYTHON.exists():raise RuntimeError('Bundled ReportLab runtime is unavailable; see run manifest.')
    subprocess.run([str(BUNDLED_PYTHON),str(ROOT/'scripts/phase1_plot.py'),str(folder)],check=True)


def reports(findings):
    findings=sorted(findings,key=lambda r:int(r['exhibit'][1:]))
    core.write_csv(core.OUT/'exhibits.csv',findings)
    questions={'Q1':('Menu measurement',['X1','X2']),'Q2':('Expansion versus repackaging',['X3','X5','X8','X9','X12']),
        'Q3':('Inventory scaling',['X4']),'Q4':('Threshold margins',['X6','X7']),'Q5':('Who uses bulk packs',['X10','X11','X12']),
        'Q6':('Why sellers offer menus',[])}
    levels={'ESTABLISHED':3,'CONSISTENT-WITH':2,'PROMISING':1,'NOT ESTABLISHED':0}
    observed={r['exhibit']:r for r in findings}
    rankings=[]
    for question,(title,exhibits) in questions.items():
        available=[observed[x] for x in exhibits if x in observed]
        score=sum(levels[r['claim_level']] for r in available)/len(available) if available else 0
        rankings.append(dict(question=question,title=title,descriptive_support_score=score,exhibits=','.join(exhibits),
            interpretation='Mean descriptive claim score (0-3); not a statistical confidence score.' if exhibits else 'Requires inferred costs/types in later model phases.'))
    rankings.sort(key=lambda r:(-r['descriptive_support_score'],r['question']))
    for i,r in enumerate(rankings,1):r['rank']=i
    core.write_csv(core.OUT/'question_ranking.csv',rankings)
    md=['# Phase 1 — exhibits','', 'Built from verified Phase 0 purchases. The architecture is unchanged; this phase supplies descriptive evidence and inputs for subsequent schedule learning.',
        '', '| Exhibit | Finding | Claim |','|---|---|---|']
    for r in findings:md.append(f"| [{r['exhibit']}](../results/p1/{r['exhibit']}.svg) {r['title']} | {r['finding']} | {r['claim_level']} |")
    md += ['', '**Question priority from current descriptive support:** '+ ' → '.join(r['question']+' ('+r['title']+')' for r in rankings)+'.',
        '', 'The ranking averages the explicitly reported descriptive claim scores; it is a planning aid, not a test statistic. Q6 awaits inferred costs/types.',
        '', 'The gallery links each figure, underlying tables and the specified alternative-explanation check: [open exhibits](../results/p1/index.html). Price-menu maps outside the recorded Iowa fields remain observed-price diagnostics. Iowa events use only the clean July–October 2025 posted-price window. Austin follow-ups are candidates, not attributed avoidance. Amazon pack results use only the eligible title-audited families; survey income is held fixed.',
        '', 'The Phase 1 gate is the complete exhibit set, one finding and claim per exhibit, alternative-explanation checks and the question ranking. Formal causal estimates, buyer bootstrap and V7 belong to Phase 3. No learned schedule, elasticity, consumption recovery or counterfactual is asserted here.']
    if len(findings)==12 and core.OUT.name!='cpu_fixture':
        (ROOT/'docs/phase1_report.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    cards=[]
    for r in findings:
        links=' · '.join('<a href="'+html.escape(f)+'">'+html.escape(f)+'</a>' for f in r['evidence'].split(';'))
        cards.append('<section id="'+r['exhibit']+'"><h2>'+html.escape(r['exhibit']+' — '+r['title'])+'</h2><p class="claim">'+html.escape(r['claim_level'])+'</p><p>'+html.escape(r['finding'])+'</p><img src="'+r['exhibit']+'.svg" alt="'+html.escape(r['title'])+'"><p><b>Alternative-explanation check:</b> '+html.escape(r['boring_explanation_check'])+'</p><p class="files">'+links+'</p></section>')
    page='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>POME — Phase 1 exhibits</title><style>body{font:16px/1.6 system-ui;color:#182b43;background:#f3f5f8;max-width:1100px;margin:40px auto;padding:0 24px}h1{font-size:36px}h2{font-size:23px}.claim{font-weight:650;color:#285e9e}section{background:white;border:1px solid #dce2ea;border-radius:12px;margin:26px 0;padding:26px}img{width:100%;height:auto}.files{font-size:13px;overflow-wrap:anywhere}a{color:#2356a8}nav a{margin-right:16px}</style><h1>Quantity schedules and purchase timing</h1><p>Phase 1 · Twelve descriptive exhibits · CPU build</p><p>Figures use verified Phase 0 lines. Their data and qualifications are linked below; the six-step model design remains unchanged.</p><nav>'+''.join('<a href="#'+r['exhibit']+'">'+r['exhibit']+'</a>' for r in findings)+'</nav>'+''.join(cards)+'</html>'
    (core.OUT/'index.html').write_text(page,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exhibit',choices=['X'+str(i) for i in range(1,13)])
    parser.add_argument('--fixture',action='store_true',help='Build all charts on the small CPU fixture, without production inputs.')
    args=parser.parse_args()
    if args.fixture:core.OUT=ROOT/'results/p1/cpu_fixture'
    core.OUT.mkdir(parents=True,exist_ok=True)
    modules=[importlib.import_module(name) for name in MODULES]
    for module in modules:module.OUT=core.OUT
    manifest=dict(status='RUNNING',phase=1,device='CPU',started_utc=now(),stages=[],code_sha256={})
    for p in sorted(list((ROOT/'scripts').glob('phase1_*.py'))+[Path(__file__),ROOT/'tests/test_phase1.py']):
        manifest['code_sha256'][str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    def journal():
        path=core.OUT/'run_manifest.json';pending=path.with_suffix('.pending')
        pending.write_text(json.dumps(manifest,indent=2,default=str),encoding='utf-8');pending.replace(path)
    def step(name,fn):
        started=time.perf_counter();s=dict(name=name,status='RUNNING',started_utc=now());manifest['stages'].append(s);journal()
        print(now(),name,flush=True);result=fn();s.update(status='PASS',seconds=round(time.perf_counter()-started,3));journal();return result
    journal();db=None
    try:
        def cpu_test():
            p=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-p','test_phase1.py','-v'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            (core.OUT/'cpu_dry_run.txt').write_text(p.stdout,encoding='utf-8')
            if p.returncode:print(p.stdout,flush=True);raise RuntimeError('CPU dry run failed.')
        if not args.fixture:step('Representative CPU dry run',cpu_test)
        db=core.connect(':memory:' if args.fixture else core.OUT/'cache.duckdb')
        if args.fixture:
            from phase1_fixture import fixture
            fixture(db);step('Prepare CPU fixture',lambda:core.prepare(db))
        else:
            core.load_inputs(db)
            stamp,inputs=signature();manifest['input_fingerprint']=stamp;manifest['inputs']=inputs
            cachefile=core.OUT/'cache_signature.json'
            cached=json.loads(cachefile.read_text()) if cachefile.exists() else None
            present={r[0] for r in db.execute('SHOW TABLES').fetchall()}
            if cached and cached.get('signature')==stamp and {'daily','cycles','annual','item_month','orders','amazon_features','events'}<=present:
                manifest['cache']='Reused shared aggregates for unchanged Phase 0 inputs and core code.'
            else:
                step('Build shared thin aggregates',lambda:core.prepare(db))
                cachefile.write_text(json.dumps(dict(signature=stamp)),encoding='utf-8')
        previous=[]
        if args.exhibit and (core.OUT/'exhibits.csv').exists():
            with (core.OUT/'exhibits.csv').open(encoding='utf-8',newline='') as f:previous=list(__import__('csv').DictReader(f))
        findings=[r for r in previous if r['exhibit']!=args.exhibit]
        numbers=[int(args.exhibit[1:])] if args.exhibit else range(1,13)
        for i in numbers:
            fn=next(getattr(m,'x'+str(i)) for m in modules if hasattr(m,'x'+str(i)))
            findings.append(step('Build X'+str(i),lambda fn=fn:fn(db)))
        step('Render standalone vector figures',lambda:render_figures(core.OUT))
        step('Write exhibit gallery and report',lambda:reports(findings))
        if not args.exhibit and len(findings)!=12:raise RuntimeError('Incomplete exhibit set.')
        for r in findings:
            for path in [r['exhibit']+'.svg']+r['evidence'].split(';'):
                if not (core.OUT/path).exists():raise RuntimeError('Missing exhibit artifact: '+path)
        manifest.update(status='PASS' if len(findings)==12 else 'PARTIAL_EXHIBIT_BUILD',finished_utc=now(),exhibits=len(findings));journal()
    except BaseException as exc:
        manifest.update(status='FAILED',error=str(exc),traceback=traceback.format_exc(),finished_utc=now());journal();raise
    finally:
        if db is not None:db.close()


if __name__=='__main__':main()

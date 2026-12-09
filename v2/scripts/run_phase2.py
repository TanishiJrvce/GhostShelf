"""Build Phase 2 entities, robust step menus, blind notch detections and order cycles."""
import argparse
import ctypes
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime,timezone
from pathlib import Path

import phase2_data as data
from phase2_data import ROOT,OUT,DATA,literal,records,export,dump

BUNDLED = Path('C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1207-868-0_26.1207.868.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe')


def now():
    return datetime.now(timezone.utc).isoformat()


def peak_mb():
    if os.name!='nt':
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1)
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('PageFaultCount',ctypes.c_ulong)]+[(k,ctypes.c_size_t) for k in
            ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
             'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    p=Counters();p.cb=ctypes.sizeof(p)
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    handle=ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
    if not ctypes.windll.psapi.GetProcessMemoryInfo(handle,ctypes.byref(p),p.cb):
        raise OSError('Cannot measure process memory.')
    return round(p.PeakWorkingSetSize/1024**2,1)


def train_menus(db):
    export(db,OUT/'menu_cells.csv',"SELECT * FROM menu_cells ORDER BY market,product,month,menu_list",False)
    pending=OUT/'learned_menus.jsonl.pending'
    with (OUT/'menu_training.txt').open('w',encoding='utf-8') as log:
        process=subprocess.Popen([str(BUNDLED),str(ROOT/'scripts/phase2_menu.py'),str(OUT/'menu_cells.csv'),str(pending)],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',bufsize=1)
        for line in process.stdout:
            log.write(line);log.flush();print(line.rstrip(),flush=True)
        if process.wait():
            raise RuntimeError('Menu training failed; see menu_training.txt')
    pending.replace(OUT/'learned_menus.jsonl')
    db.execute('CREATE OR REPLACE TABLE schedules AS SELECT * FROM read_json_auto('+literal(OUT/'learned_menus.jsonl')+
        ',format=\'newline_delimited\',sample_size=-1)')
    export(db,DATA/'schedules.parquet','SELECT * FROM schedules')
    export(db,OUT/'schedules.csv',"SELECT schedule_key,market,product,month,menu_list,model,base_price,breaks,discounts,packs,"
        'explained_fraction,flat_explained_fraction,lines,q_min,q_max,status FROM schedules',False)
    db.execute("""CREATE OR REPLACE TABLE menu_fit_summary AS SELECT market,count(*) AS schedules,sum(lines) AS lines,
        sum(lines*explained_fraction)/sum(lines) AS explained_fraction,
        sum(lines*explained_at_5pct)/sum(lines) AS explained_at_5pct,
        count(*) FILTER(WHERE model IN ('all_units','incremental')) AS step_schedules,
        sum(lines) FILTER(WHERE model IN ('all_units','incremental')) AS step_schedule_lines,
        count(*) FILTER(WHERE model='unresolved') AS unresolved_schedules,
        sum(lines) FILTER(WHERE model='unresolved') AS unresolved_lines FROM schedules GROUP BY 1""")
    export(db,OUT/'menu_fit_summary.csv','SELECT * FROM menu_fit_summary',False)


def link_cycles(db):
    # Unsupplied pack families and compliance schedules stay explicitly unobserved.
    db.execute("""CREATE OR REPLACE TABLE linked_cycles AS SELECT c.*,s.model AS schedule_model,
        CASE WHEN s.schedule_key IS NULL AND c.market='austin' THEN 'COMPLIANCE_COST_NOT_A_PRICE_MENU'
             WHEN s.schedule_key IS NULL THEN 'NO_AUDITED_PACK_FAMILY'
             WHEN c.observed_lists>1 THEN 'MULTIPLE_OBSERVED_LISTS_ON_DAY'
             ELSE s.status END AS schedule_status,
        CASE WHEN s.schedule_key IS NOT NULL AND s.model<>'unresolved' AND c.observed_lists=1 THEN s.schedule_key END AS fitted_schedule_key
        FROM cycles c LEFT JOIN schedules s USING(schedule_key)""")
    export(db,DATA/'cycles.parquet','SELECT * FROM linked_cycles')
    export(db,OUT/'cycle_summary.csv',"SELECT market,count(*) AS purchase_spells,sum(lines) AS lines,"
        'count(*) FILTER(WHERE left_censored) AS left_censored,count(*) FILTER(WHERE right_censored) AS right_censored,'
        'count(*) FILTER(WHERE NOT buyer_observed) AS unidentified_buyer_spells,'
        'count(*) FILTER(WHERE fitted_schedule_key IS NOT NULL) AS linked_menu_spells,'
        'count(*) FILTER(WHERE quantity_incomplete) AS incomplete_quantity_spells,'
        'median(gap_to_next_days) AS median_gap_days,median(gap_to_next_occasions) AS median_gap_occasions '
        'FROM linked_cycles GROUP BY 1',False)


def gate_and_report(db,manifest):
    # Validate the actual posted-price field separately: it never enters fitting.
    db.execute("""CREATE OR REPLACE TABLE posted_validation AS SELECT count(*) AS observed_posted_lines,
        count(*) FILTER(WHERE abs(s.base_price-m.posted_price)<=.01*m.posted_price+.005) AS flat_price_matches,
        count(*) FILTER(WHERE s.model<>'flat') AS nonflat_lines,
        count(*) FILTER(WHERE m.date>=DATE '2025-11-01') AS rounded_window_lines
        FROM mapped m JOIN schedules s ON s.market=m.market AND s.product=m.model_product
          AND cast(s.month AS DATE)=m.menu_month AND s.menu_list=m.menu_list
        WHERE m.market='iowa' AND m.posted_price>0 AND m.date<DATE '2025-11-01'""")
    export(db,OUT/'posted_price_validation.csv','SELECT * FROM posted_validation',False)
    summaries=records(db,'SELECT * FROM menu_fit_summary ORDER BY market')
    iowa=next(r for r in summaries if r['market']=='iowa')
    posted=records(db,'SELECT * FROM posted_validation')[0]
    gate=dict(explanation_target=.95,relative_tolerance=.01,
        observed_money_resolution_added=True,transaction_explanation=iowa['explained_fraction']>=.95,
        iowa_all_identified_schedules_flat=iowa['step_schedules']==0,
        iowa_unresolved_schedules=iowa['unresolved_schedules'],iowa_unresolved_lines=iowa['unresolved_lines'],
        observed_posted_matches=(posted['flat_price_matches']/posted['observed_posted_lines']>=.95)
            if posted['observed_posted_lines'] else False,
        posted_price_validation=posted,interpretation='Retail and Amazon menus remain inferred transaction schedules; no posted catalogue was observed.')
    gate['passed']=all(gate[k] for k in ('transaction_explanation','iowa_all_identified_schedules_flat','observed_posted_matches'))
    dump(OUT/'menu_gate.json',gate)
    status='PASS' if gate['passed'] else 'BUILT_GATE_NOT_PASSED'
    if gate['passed']:
        from phase2_schedule import file_sha256
        digest=file_sha256(DATA/'schedules.parquet')
        dump(OUT/'frozen_menu.json',dict(status='FROZEN',sha256=digest,path=str((DATA/'schedules.parquet').relative_to(ROOT)),
            gate=gate,code_sha256=manifest['code_sha256'],frozen_utc=now()))
    elif (OUT/'frozen_menu.json').exists():
        dump(OUT/'frozen_menu.json',dict(status='INVALIDATED_BY_CURRENT_GATE',gate=gate))
    entities=records(db,'SELECT market,count(*) AS entities FROM orders GROUP BY 1')
    cycle_counts=records(db,'SELECT market,count(*) AS spells FROM linked_cycles GROUP BY 1')
    text=['# Phase 2 — schedules, entities and order cycles','',f'Build status: **{status}**. CPU build; raw files and completed Phase 0/1 outputs unchanged.','',
        'Orders, buyers, products, product lines and line-to-entity links are stored in `data/processed/phase2`. Unknown identities are scoped to their recorded order. Amazon orders are explicitly purchase-day proxies. Iowa store locations retain their observed date ranges; purchase value is a recorded-size proxy, not floor space.','',
        '| Market | Menus | Lines | Explained at 1% plus money resolution | Identified step menus | Unresolved menus |',
        '|---|---:|---:|---:|---:|---:|']
    for row in summaries:
        text.append(f"| {row['market']} | {row['schedules']:,} | {row['lines']:,} | {row['explained_fraction']:.2%} | {row['step_schedules']:,} | {row['unresolved_schedules']:,} |")
    text+=['',f"Iowa's observed posted-field comparison matches {posted['flat_price_matches']:,} of {posted['observed_posted_lines']:,} clean-window lines. Posted fields were held out of fitting. Freeze gate: **{'passed' if gate['passed'] else 'not passed'}**.",'',
        'All-unit and incremental discounts are fitted separately with robust likelihood, shared group candidates and smooth step sharpening. Sparse or unresolved menus remain identified in the output. Amazon alternatives are observed audited pack listings; no continuous pack quantity is invented. Retail customer-ID status is an observed grouping, not verified access to a posted price list.','',
        'The Austin detector searches log-amount distributions at three scales without legal values as inputs. `detected_discontinuities.csv` records the search; `threshold_comparison.csv` subsequently compares the candidates with legal leads and placebos. Scores are descriptive search scores, not corrected significance tests. An order total need not be the legal contract running variable.','',
        '| Market | Orders / day proxies | Buyer-product purchase-day spells |','|---|---:|---:|']
    for row in entities:
        text.append(f"| {row['market']} | {row['entities']:,} | {next(x['spells'] for x in cycle_counts if x['market']==row['market']):,} |")
    text+=['','Cycle records include next gaps in days and distinct buyer purchase days, prior-calendar-year purchases, missing quantities and observation-boundary censoring. Multiple same-day source invoices remain counted; their within-day ordering is not invented. Prior purchases are not consumption.','',
        'Unresolved menus contribute zero explained lines to the gate. Their candidate fits remain in the schedule table for diagnosis, and the cost API rejects them. No transaction is erased or silently assigned the dominant price.', '',
        '[Gallery](../results/p2/index.html) · [Methods](phase2_methods.md) · [Run manifest](../results/p2/run_manifest.json) · [Menu gate](../results/p2/menu_gate.json)']
    (ROOT/'docs/phase2_report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    return status,gate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',action='store_true',help='Reuse entity/aggregate stage when its input and source fingerprint matches.')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    manifest=dict(status='RUNNING',phase=2,started_utc=now(),device='CPU',stages=[],code_sha256={})
    for path in sorted((ROOT/'scripts').glob('*phase2*.py')):
        manifest['code_sha256'][str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    input_paths=([ROOT/'results/p0/restart/run_manifest.json',ROOT/'results/p1/run_manifest.json',
        ROOT/'results/p0/restart/amazon_pack_families_audited.csv']+
        [ROOT/'data/lines/restart'/m/'verified.parquet' for m in data.MARKETS]+
        [ROOT/'data/interim/restart/amazon/survey.parquet']+
        sorted((ROOT/'data/interim/restart/iowa').glob('*.parquet')))
    manifest['inputs']=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in input_paths]
    fingerprint=hashlib.sha256(json.dumps(dict(inputs=manifest['inputs'],functions=[inspect.getsource(f) for f in
        (data.build_entities,data.add_attributes,data.build_menu_cells)]),sort_keys=True).encode()).hexdigest()
    cycle_fingerprint=hashlib.sha256((fingerprint+inspect.getsource(data.build_cycles)).encode()).hexdigest()
    def journal():
        dump(OUT/'run_manifest.json',manifest)
    def step(name,fn):
        stage=dict(name=name,status='RUNNING',started_utc=now());manifest['stages'].append(stage);journal()
        print(now(),name,flush=True);start=time.perf_counter();value=fn()
        stage.update(status='PASS',seconds=round(time.perf_counter()-start,3),parent_peak_working_set_mb=peak_mb());journal();return value
    def dry_run():
        commands=[(sys.executable,'test_phase2_data.py'),(str(BUNDLED),'test_phase2_menu.py')]
        log=[]
        for interpreter,pattern in commands:
            result=subprocess.run([interpreter,'-m','unittest','discover','-s',str(ROOT/'tests'),'-p',pattern,'-v'],
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            log.append(result.stdout)
            (OUT/'cpu_dry_run.txt').write_text('\n'.join(log),encoding='utf-8')
            if result.returncode:
                raise RuntimeError('Representative CPU dry run failed. See cpu_dry_run.txt')
    journal();db=None
    try:
        step('Representative CPU dry run',dry_run)
        db=data.connect(OUT/'build.duckdb',OUT/'spill');data.inputs(db)
        cache=OUT/'entity_cache.json'
        reused=args.resume and cache.exists() and json.loads(cache.read_text()).get('fingerprint')==fingerprint
        if not reused:
            step('Build linked entity tables',lambda:data.build_entities(db))
            step('Attach recorded buyer attributes',lambda:data.add_attributes(db))
            step('Build menu sufficient statistics',lambda:data.build_menu_cells(db))
            dump(cache,dict(fingerprint=fingerprint,created_utc=now()))
        cycle_cache=OUT/'cycle_cache.json'
        reused_cycles=args.resume and cycle_cache.exists() and json.loads(cycle_cache.read_text()).get('fingerprint')==cycle_fingerprint
        if not reused_cycles:
            partition_info=step('Build buyer-product sequences',lambda:data.build_cycles(db))
            dump(OUT/'sequence_partitions.json',partition_info)
            dump(cycle_cache,dict(fingerprint=cycle_fingerprint,created_utc=now()))
        manifest['reused_entity_aggregates']=reused
        manifest['reused_cycle_aggregates']=reused_cycles
        checks=step('Check entity links',lambda:data.validate_entities(db));dump(OUT/'entity_counts.json',checks)
        step('Store entity and sequence tables',lambda:data.export_data(db))
        export(db,OUT/'menu_coverage.csv','SELECT * FROM menu_coverage',False)
        step('Learn robust differentiable menus',lambda:train_menus(db))
        def detector():
            from phase2_detector import build
            build(db)
            export(db,OUT/'detected_discontinuities.csv','SELECT * FROM detected_breaks ORDER BY channel,period,score DESC',False)
            export(db,OUT/'threshold_comparison.csv','SELECT * FROM threshold_comparison',False)
        step('Search Austin discontinuities without legal thresholds',detector)
        step('Link frozen-menu candidates to order cycles',lambda:link_cycles(db))
        step('Render learned-menu and discovery gallery',lambda:subprocess.run([str(BUNDLED),str(ROOT/'scripts/phase2_figures.py'),str(OUT)],check=True))
        status,gate=step('Evaluate menu gate and write results',lambda:gate_and_report(db,manifest))
        manifest.update(status=status,gate_passed=gate['passed'],finished_utc=now());journal()
        print(status,flush=True)
    except BaseException as error:
        manifest.update(status='FAILED',error=str(error),traceback=traceback.format_exc(),finished_utc=now());journal();raise
    finally:
        if db is not None:db.close()


if __name__=='__main__':
    main()

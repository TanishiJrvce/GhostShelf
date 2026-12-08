"""Read-only cross-phase lineage and artifact audit; never rebuilds a phase."""
import argparse,ast,csv,hashlib,json,sys,time
from pathlib import Path
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/audit_p0_p4'
sys.path.insert(0,str(ROOT/'.deps'))
import duckdb


def dump(name,value):
    path=OUT/name;path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(path.suffix+'.pending');pending.write_text(json.dumps(value,indent=2,default=str),encoding='utf-8');pending.replace(path)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()


def literal(path):return "'"+str(path).replace("'","''")+"'"


def rows(db,query):
    result=db.execute(query);keys=[v[0] for v in result.description]
    return [dict(zip(keys,row)) for row in result.fetchall()]


def db_connect():
    db=duckdb.connect();db.execute("SET memory_limit='2GB'");db.execute('SET threads=1')
    (OUT/'spill').mkdir(parents=True,exist_ok=True);db.execute('SET temp_directory='+literal(OUT/'spill'));return db


def metadata():
    records=[]
    for phase in ('p0/restart','p1','p2','p3','p4'):
        path=ROOT/'results'/phase/'run_manifest.json';m=json.loads(path.read_text());changed=[];missing=[]
        for relative,expected in m.get('code_sha256',{}).items():
            source=ROOT/relative
            if not source.exists():missing.append(relative)
            elif sha(source)!=expected:changed.append(relative)
        changed_inputs=[]
        for entry in m.get('inputs',[]):
            if isinstance(entry,dict):relative,size,mtime=entry['path'],entry['bytes'],entry['mtime_ns']
            else:
                if len(entry)!=3:continue
                relative,size,mtime=entry
            if relative=='core_code':continue
            source=ROOT/relative
            if not source.exists() or source.stat().st_size!=size or source.stat().st_mtime_ns!=mtime:changed_inputs.append(relative)
        records.append(dict(phase=phase,status=m['status'],manifest_sha256=sha(path),code_files=len(m.get('code_sha256',{})),
            changed_code=changed,missing_code=missing,changed_input_metadata=changed_inputs,
            real_purchase_rows_used=m.get('real_purchase_rows_used'),scalable_actor_v1_passed=m.get('scalable_actor_v1_passed')))
    raw=[]
    with (ROOT/'results/p0/restart/raw_inventory.csv').open(newline='',encoding='utf-8') as stream:inventory=list(csv.DictReader(stream))
    for line in (ROOT/'docs/raw_checksums.txt').read_text().splitlines():
        expected,name=line.split(maxsplit=1);name=name.lstrip('*').replace('\\','/');path=ROOT/'data/raw'/name
        actual=sha(path) if path.exists() else None
        old={r['expected_sha256'] for r in inventory if r['file'].replace('\\','/')==name}
        raw.append(dict(path=name,bytes=path.stat().st_size if path.exists() else None,checksum_matches=actual==expected.lower(),
            original_inventory_agrees=old=={expected.lower()}))
        print('Raw checksum:',name,actual==expected.lower(),flush=True)
    frozen=json.loads((ROOT/'results/p2/frozen_menu.json').read_text());menu_matches=sha(ROOT/frozen['path'])==frozen['sha256']
    freeze=json.loads((ROOT/'results/p4/frozen_decoder.json').read_text())
    decoder=dict(status=freeze['status'],weights_match=all(sha(ROOT/'results/p4'/p)==h for p,h in freeze['weights_sha256'].items()),
        implementation_matches=all(sha(ROOT/'scripts'/p)==h for p,h in freeze['code_sha256'].items()))
    dump('integrity.json',dict(phases=records,raw_files=raw,frozen_menu_checksum_matches=menu_matches,original_decoder=decoder))


def dependency_graph():
    graphs={}
    for entry in ('phase4_train_single','phase4_train_basket','phase4_train_joint_value'):
        visited={};pending=[entry]
        while pending:
            name=pending.pop()
            if name in visited:continue
            path=ROOT/'scripts'/(name+'.py')
            if not path.exists():continue
            tree=ast.parse(path.read_text(encoding='utf-8'));imports=[];literals=[]
            for node in ast.walk(tree):
                if isinstance(node,ast.Import):imports.extend(n.name.split('.')[0] for n in node.names)
                elif isinstance(node,ast.ImportFrom) and node.module:imports.append(node.module.split('.')[0])
                elif isinstance(node,ast.Constant) and isinstance(node.value,str) and len(node.value)<220:
                    if any(s in node.value for s in ('data/','results/','.pt','.npz','phase3')):literals.append(node.value)
            local=[n for n in imports if (ROOT/'scripts'/(n+'.py')).exists()]
            visited[name]=dict(imports=local,data_literals=literals);pending.extend(local)
        graphs[entry]=visited
    dump('training_dependency_graph.json',graphs)


def data_audit(dry=False):
    db=db_connect();records=[];p2=ROOT/'data/processed/phase2'
    db.execute('CREATE VIEW links AS SELECT * FROM read_parquet('+literal(p2/'line_entities.parquet')+')')
    db.execute('CREATE VIEW cycles AS SELECT * FROM read_parquet('+literal(p2/'cycles.parquet')+')')
    inventory=list(csv.DictReader((ROOT/'results/p0/restart/raw_inventory.csv').open(newline='',encoding='utf-8')))
    for market in ('iowa','online_retail_ii','amazon','austin'):
        verified=ROOT/'data/lines/restart'/market/'verified.parquet';aside=verified.with_name('set_aside.parquet')
        db.execute('CREATE OR REPLACE VIEW ledger AS SELECT * FROM read_parquet('+literal(verified)+')'+(' LIMIT 1000' if dry else ''))
        check=rows(db,"""SELECT count(*) AS purchases,sum(amount) AS amount,sum(quantity) AS quantity,
            count(*) FILTER(WHERE disposition<>'purchase' OR amount<=0 OR NOT isfinite(amount) OR date IS NULL OR product IS NULL) AS invalid_purchase,
            count(*) FILTER(WHERE quantity IS NOT NULL AND (quantity<=0 OR NOT isfinite(quantity))) AS invalid_quantity,
            count(*) FILTER(WHERE line_id<>market||':'||source||':'||cast(source_row AS VARCHAR)) AS changed_line_id,
            count(*) FILTER(WHERE posted_price IS NOT NULL) AS posted_quotes,
            count(*) FILTER(WHERE buyer IS NULL) AS missing_buyers,
            count(*) FILTER(WHERE quantity IS NOT NULL AND price_paid IS NOT NULL AND abs(amount-quantity*price_paid)>1e-6*greatest(1,abs(amount))) AS money_identity_exceptions
            FROM ledger""")[0]
        check['market']=market
        if not dry:
            db.execute('CREATE OR REPLACE VIEW all_rows AS SELECT source,source_row FROM ledger UNION ALL SELECT source,source_row FROM read_parquet('+literal(aside)+')')
            lineage=rows(db,'SELECT source,count(*) AS n,count(DISTINCT source_row) AS unique_rows,min(source_row) AS first,max(source_row) AS last FROM all_rows GROUP BY source')
            expected={r['member'] or r['file']:int(r['rows']) for r in inventory if r['market']==market and (market!='amazon' or 'amazon-purchases' in r['file'])}
            # Source strings may contain the archive name; match the exported
            # member basename, and require one unambiguous inventory row.
            for r in lineage:
                source=r['source'].replace('\\','/');member=source.split('::')[-1]
                matching=[n for name,n in expected.items() if name==source or name==member or Path(name).name==Path(member).name]
                r['expected_rows']=matching[0] if len(matching)==1 else None
                r['exact_source_row_coverage']=len(matching)==1 and r['n']==r['unique_rows']==matching[0] and r['first']==1 and r['last']==matching[0]
            check['lineage']=lineage
            check['set_aside']=db.execute('SELECT count(*) FROM read_parquet('+literal(aside)+')').fetchone()[0]
            check['p2_links']=rows(db,"SELECT count(*) AS n,count(DISTINCT line_id) AS unique_line_ids,count(*) FILTER(WHERE buyer_key IS NULL OR order_key IS NULL OR model_product IS NULL) AS missing_keys FROM links WHERE market=?".replace('?',literal(market)))[0]
            check['missing_p2_links']=db.execute('SELECT count(*) FROM ledger l ANTI JOIN (SELECT line_id FROM links WHERE market='+literal(market)+') e USING(line_id)').fetchone()[0]
            check['extra_p2_links']=db.execute('SELECT count(*) FROM (SELECT line_id FROM links WHERE market='+literal(market)+') e ANTI JOIN ledger l USING(line_id)').fetchone()[0]
            check['cycles']=rows(db,'SELECT sum(lines) AS source_lines,sum(amount) AS amount,sum(quantity) AS quantity,sum(missing_quantity_lines) AS missing_quantity_lines,count(*) FILTER(WHERE next_date IS NOT NULL AND next_date<=date) AS nonpositive_next_gaps FROM cycles WHERE market='+literal(market))[0]
            if market=='austin':
                check['zero_pair_normalization']=rows(db,"""SELECT count(*) FILTER(WHERE quantity_recorded=0 AND price_recorded=0 AND amount>0) AS source_pairs,
                    count(*) FILTER(WHERE quantity_recorded=0 AND price_recorded=0 AND amount>0 AND quantity IS NULL AND price_paid IS NULL AND contains(flags,'zero_pair_with_positive_amount_normalized_to_missing')) AS retained_and_flagged FROM ledger""")[0]
        records.append(check);dump('data_dry_run.json' if dry else 'lineage_and_accounting.json',dict(status='RUNNING' if not dry else 'DRY_RUN',markets=records))
        print('Ledger checked:',market,check['purchases'],flush=True)
    if not dry:
        family=ROOT/'results/p0/restart/amazon_pack_families_audited.csv'
        families=rows(db,'SELECT count(*) AS rows,count(DISTINCT product) AS unique_products,count(*) FILTER(WHERE try_cast(units_per_listing AS DOUBLE)<=0 OR units_per_listing IS NULL) AS invalid_pack_units FROM read_csv('+literal(family)+',header=true,all_varchar=true)')[0]
        survey=rows(db,'SELECT count(*) AS rows,count(DISTINCT buyer_key) AS unique_buyers FROM read_parquet('+literal(p2/'amazon_attributes.parquet')+')')[0]
        dump('lineage_and_accounting.json',dict(status='COMPLETE',markets=records,amazon_families=families,amazon_attributes=survey))
    db.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('dry','integrity','data','all'),default='dry');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter();manifest=dict(status='RUNNING',stage=args.stage,started_utc=datetime.now(timezone.utc).isoformat(),device='CPU',production_outputs_modified=False)
    dump('run_manifest.json',manifest)
    try:
        if args.stage=='dry':data_audit(True)
        else:
            if args.stage in ('integrity','all'):metadata();dependency_graph()
            if args.stage in ('data','all'):
                if not (OUT/'data_dry_run.json').exists():raise RuntimeError('Run the representative ledger CPU dry run first.')
                data_audit(False)
        manifest['status']='CHECKS_COMPLETED_PENDING_INTERPRETATION'
    except BaseException as error:manifest.update(status='FAILED',error=str(error));raise
    finally:manifest['seconds']=time.perf_counter()-start;dump('run_manifest.json',manifest)


if __name__=='__main__':main()

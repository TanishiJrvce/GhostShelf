"""Fresh Phase 0 audit. Only raw inputs and the checksum manifest are read.

Run: python v2/scripts/phase0_restart.py [inventory|profile|lines|facts|cards|all]
No network access; no model fitting. See docs/phase0_restart.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.deps'))
import duckdb

RAW = ROOT / 'data/raw'
INTERIM = ROOT / 'data/interim/restart'
OUT = ROOT / 'results/p0/restart'
LINES = ROOT / 'data/lines/restart'
CARDS = ROOT / 'docs/data_cards/restart'
MARKETS = ('iowa', 'austin', 'online_retail_ii', 'amazon')
PROVENANCE={
    'iowa':('https://data.iowa.gov/catalog/dataset/1262','2024 catalogue CC BY 4.0; each annual export licence UNCONFIRMED'),
    'online_retail_ii':('https://archive.ics.uci.edu/dataset/502/online+retail+ii','CC BY 4.0; local Parquet conversion provenance UNCONFIRMED'),
    'austin':('https://data.austintexas.gov/d/3ebq-e9iz','UNCONFIRMED snapshot reuse terms'),
    'amazon':('https://doi.org/10.7910/DVN/YGLYDY','UNCONFIRMED Data Use Agreement; primary page blocked')}


def q(s):
    return '"' + str(s).replace('"', '""') + '"'


def lit(s):
    return "'" + str(s).replace("'", "''") + "'"


def log(s):
    print(datetime.now(timezone.utc).isoformat(timespec='seconds'), s, flush=True)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending=path.with_name(path.name+'.pending')
    with pending.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]) if rows else fields or [])
        w.writeheader()
        w.writerows(rows)
    pending.replace(path)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def connect():
    (OUT / 'spill').mkdir(parents=True, exist_ok=True)
    db = duckdb.connect()
    db.execute("SET memory_limit='2GB'")
    db.execute('SET threads=2')
    db.execute("SET preserve_insertion_order=true")
    db.execute('SET temp_directory=' + lit(OUT / 'spill'))
    return db


def records(db, sql):
    c = db.execute(sql)
    cols = [d[0] for d in c.description]
    return [dict(zip(cols, row)) for row in c.fetchall()]


def export(db, sql, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = 'PARQUET, COMPRESSION ZSTD' if path.suffix == '.parquet' else 'CSV, HEADER true'
    pending=path.with_name(path.name+'.pending')
    db.execute(f'COPY ({sql}) TO {lit(pending)} (FORMAT {fmt})')
    pending.replace(path)


def parquet_view(db, market, auxiliary=None):
    directory = INTERIM / market
    paths = sorted(directory.glob('*.parquet'))
    if market == 'amazon':
        paths = [p for p in paths if p.stem == (auxiliary or 'amazon-purchases')]
    if not paths:
        raise RuntimeError(f'Run inventory first: missing {directory}')
    db.execute('CREATE OR REPLACE VIEW raw AS SELECT * FROM read_parquet([' +
               ','.join(lit(p) for p in paths) + '], union_by_name=true)')
    return [r[0] for r in db.execute('DESCRIBE raw').fetchall() if not r[0].startswith('_p0_')]


def inventory():
    db = connect()
    expected = {}
    for line in (ROOT / 'docs/raw_checksums.txt').read_text().splitlines():
        checksum, name = line.split(maxsplit=1)
        expected[name.lstrip('*').replace('\\', '/')] = checksum.lower()
    inventory_rows, schemas = [], []
    staging = INTERIM / '_staging'
    staging.mkdir(parents=True, exist_ok=True)
    inputs = sorted(RAW.glob('*/*'))
    inputs.sort(key=lambda p: (p.parent.name != 'iowa', p.as_posix()))
    for path in inputs:
        if not path.is_file():
            continue
        rel = path.relative_to(RAW).as_posix()
        log('hashing ' + rel)
        with path.open('rb') as f:
            sha = hashlib.file_digest(f, 'sha256').hexdigest()
        ok = 'MATCH' if sha == expected.get(rel) else 'MISMATCH' if rel in expected else 'NO_BASELINE'
        if ok != 'MATCH':
            raise RuntimeError(f'Checksum {ok}: {rel}; raw data untouched')
        members = [None]
        if path.suffix == '.zip':
            with zipfile.ZipFile(path) as z:
                members = sorted(n for n in z.namelist() if n.lower().endswith('.csv'))
        for member in members:
            source = rel + ('::' + member if member else '')
            dest = INTERIM / path.parent.name / ((Path(member).stem if member else path.stem) + '.parquet')
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = None
            if member:
                temp = staging / 'member.csv'
                with zipfile.ZipFile(path) as z, z.open(member) as a, temp.open('wb') as b:
                    shutil.copyfileobj(a, b, 8 * 1024 * 1024)
                source_path = temp
            else:
                source_path = path
            if path.suffix == '.parquet':
                scan = 'read_parquet(' + lit(source_path) + ')'
            else:
                delimiter = '\t' if path.name == 'survey.csv' else ','
                # CSV lexemes, including empty strings, are preserved as strings.
                scan = (f'read_csv({lit(source_path)}, header=true, all_varchar=true, '
                        f'delim={lit(delimiter)}, nullstr={lit("__P0_NULL_SENTINEL_NEVER_EXPECTED__")}, '
                        'strict_mode=true, parallel=false, sample_size=-1)')
            db.execute('CREATE OR REPLACE VIEW incoming AS SELECT * FROM ' + scan)
            schema = records(db, 'DESCRIBE incoming')
            n = db.execute('SELECT count(*) FROM incoming').fetchone()[0]
            export(db, f'SELECT *, {lit(source)} AS _p0_source, row_number() OVER () AS _p0_row FROM incoming', dest)
            copied = db.execute(f'SELECT count(*) FROM read_parquet({lit(dest)})').fetchone()[0]
            assert n == copied, (source, n, copied)
            schemas.extend(dict(market=path.parent.name, source=source, column=r['column_name'],
                                raw_type=r['column_type']) for r in schema)
            inventory_rows.append(dict(market=path.parent.name, file=rel, member=member or '',
                rows=n, columns=len(schema), sha256=sha, expected_sha256=expected.get(rel, ''),
                checksum_ok=ok, faithful_rows=copied, interim=str(dest.relative_to(ROOT)),
                file_mtime_utc=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
                download_date='UNCONFIRMED: mtime may reflect copying, not download',
                raw_format='parquet' if path.suffix == '.parquet' else 'CSV all fields VARCHAR',
                source_url=PROVENANCE[path.parent.name][0],licence_status=PROVENANCE[path.parent.name][1]))
            log(f'{source}: {n:,} rows, {len(schema)} fields')
            if temp:
                temp.unlink()
            write_csv(OUT / 'raw_inventory.csv', inventory_rows)
            write_csv(OUT / 'raw_columns.csv', schemas)
    db.close()


DATE_FIELDS = {'iowa': 'ordered_on', 'austin': 'award_date', 'amazon': 'Order Date',
               'online_retail_ii': 'InvoiceDate'}
NUMERIC = {
    'iowa': {'pack', 'bottle_volume_ml', 'state_bottle_cost', 'state_bottle_retail',
             'sales_bottles', 'sales_dollars', 'sales_liters', 'sales_gallons'},
    'austin': {'quantity', 'unit_price', 'itm_tot_am'},
    'online_retail_ii': {'Quantity', 'Price', 'UnitPrice'},
    'amazon': {'Quantity', 'Purchase Price Per Unit'},
}


def profile():
    db = connect()
    for market in MARKETS:
        auxiliaries = [None, 'survey', 'fields'] if market == 'amazon' else [None]
        for aux in auxiliaries:
            columns = parquet_view(db, market, aux)
            name = market + ('_' + aux if aux else '')
            date_col = DATE_FIELDS[market] if not aux else None
            if date_col not in columns and market == 'online_retail_ii':
                date_col = next(c for c in columns if c.lower().replace(' ', '') == 'invoicedate')
            month = f"strftime(try_cast({q(date_col)} AS TIMESTAMP), '%Y-%m')" if date_col else "'not_applicable'"
            fields, monthly, tops = [], [], []
            for c in columns:
                v = f'cast({q(c)} AS VARCHAR)'
                num = f'try_cast({v} AS DOUBLE)'
                missing = f'({v} IS NULL OR trim({v})=\'\')'
                expected = 'numeric' if c in NUMERIC[market] and not aux else 'date' if c == date_col else 'text'
                parse = num if expected == 'numeric' else f'try_cast({v} AS TIMESTAMP)' if expected == 'date' else None
                fail = f'count(*) FILTER (WHERE NOT {missing} AND {parse} IS NULL)' if parse else 'NULL'
                aggs = (f'count(*) AS rows, count(*) FILTER (WHERE {missing}) AS missing, '
                        f'{fail} AS parse_failures, count(*) FILTER (WHERE {num}=0) AS zeros, '
                        f'count(*) FILTER (WHERE {num}<0) AS negatives, '
                        f'min({num}) AS numeric_min, max({num}) AS numeric_max, '
                        f'min({v}) AS lexical_min, max({v}) AS lexical_max')
                r = records(db, 'SELECT ' + aggs + ' FROM raw')[0]
                fields.append(dict(market=market, table=aux or 'transactions', column=c,
                                   expected_type=expected, missing_share=r['missing']/r['rows'] if r['rows'] else None, **r))
                for r in records(db, f'SELECT {month} AS month, {aggs} FROM raw GROUP BY 1 ORDER BY 1'):
                    monthly.append(dict(column=c, **r))
                for r in records(db, f'SELECT {v} AS value, count(*) AS rows FROM raw GROUP BY 1 ORDER BY 2 DESC,1 LIMIT 5'):
                    tops.append(dict(column=c, **r))
                log('profile ' + name + ': ' + c)
            write_csv(OUT / (name + '_fields.csv'), fields)
            write_csv(OUT / (name + '_monthly.csv'), monthly)
            write_csv(OUT / (name + '_top_values.csv'), tops)
    db.close()


def num(c):
    return f'try_cast({q(c)} AS DOUBLE)'


def text(c):
    return f"nullif(trim(cast({q(c)} AS VARCHAR)), '')"


def repeated_source_rows(db, original):
    """Record ambiguous same-source repeats; without line/order evidence keep all.

    Rank compact keys rather than sorting wide title/address rows. This count is
    an annotation, never a deletion rule for Austin or Amazon.
    """
    db.execute('CREATE OR REPLACE TEMP TABLE source_repeat_keys AS SELECT _p0_source,_p0_row, '
        f'count(*) OVER(PARTITION BY _p0_source,sha256(to_json(row({original})))) AS _source_repeat_count '
        'FROM raw QUALIFY _source_repeat_count>1')
    db.execute('CREATE OR REPLACE TEMP TABLE work AS SELECT raw.*, false AS duplicate_artifact, '
        'coalesce(r._source_repeat_count,1) AS _source_repeat_count FROM raw '
        'LEFT JOIN source_repeat_keys r USING(_p0_source,_p0_row)')


def normalize(db, market):
    cols = parquet_view(db, market)
    expressions = dict(market=lit(market),
        line_id=f"{lit(market + ':')} || _p0_source || ':' || cast(_p0_row AS VARCHAR)",
        source='_p0_source', source_row='_p0_row', posted_price='NULL::DOUBLE',
        pack_size='NULL::DOUBLE', vendor='NULL::VARCHAR', product_group='NULL::VARCHAR')
    expressions.update(currency=lit('GBP' if market=='online_retail_ii' else 'USD'),
        quantity_unit=lit({'iowa':'bottle','austin':'source_unit_of_measure','online_retail_ii':'item','amazon':'listing_unit'}[market]),
        posted_price_provenance=lit('recorded_state_bottle_retail' if market=='iowa' else 'unobserved'),
        price_paid_provenance=lit('line_sales_dollars_divided_by_bottles' if market=='iowa' else 'recorded_unit_price'))
    flags = []
    original = ','.join(q(c) for c in cols)
    if market == 'iowa':
        # Keep maximum multiplicity observed in any one part; remove only cross-part copies.
        # Rank narrow SHA-256 keys rather than sorting millions of wide address/title rows.
        # JSON array serialization distinguishes nulls, empty strings and embedded separators.
        db.execute('SET threads=1')
        db.execute('SET preserve_insertion_order=false')
        db.execute('CREATE OR REPLACE TEMP TABLE duplicate_keys(_p0_source VARCHAR,_p0_row BIGINT)')
        db.execute('CREATE OR REPLACE TEMP TABLE source_repeat_keys(_p0_source VARCHAR,_p0_row BIGINT,_source_repeat_count BIGINT)')
        # The asserted artifact is overlap between parts of the SAME archive.
        # A repeated transaction in another yearly archive is a separate diagnostic.
        archives=[r[0] for r in db.execute("SELECT DISTINCT split_part(_p0_source,'::',1) FROM raw ORDER BY 1").fetchall()]
        for archive in archives:
            log('cross-part comparison '+archive)
            db.execute(f'CREATE OR REPLACE TEMP TABLE signatures AS SELECT _p0_source,_p0_row, '
                       f'sha256(to_json(row({original}))) AS signature FROM raw '
                       f"WHERE starts_with(_p0_source,{lit(archive+'::')})")
            db.execute('CREATE OR REPLACE TEMP TABLE occurrence AS SELECT *, row_number() OVER '
                       '(PARTITION BY signature,_p0_source ORDER BY _p0_row) AS _occ, '
                       'count(*) OVER(PARTITION BY signature,_p0_source) AS _source_repeat_count FROM signatures')
            db.execute('INSERT INTO source_repeat_keys SELECT _p0_source,_p0_row,_source_repeat_count '
                       'FROM occurrence WHERE _source_repeat_count>1')
            db.execute('INSERT INTO duplicate_keys SELECT _p0_source,_p0_row FROM occurrence '
                       'QUALIFY row_number() OVER(PARTITION BY signature,_occ ORDER BY _p0_source,_p0_row)>1')
            db.execute('DROP TABLE occurrence')
            db.execute('DROP TABLE signatures')
        db.execute('CREATE OR REPLACE TEMP TABLE work AS SELECT raw.*, d._p0_row IS NOT NULL AS duplicate_artifact, '
                   'coalesce(r._source_repeat_count,1) AS _source_repeat_count '
                   'FROM raw LEFT JOIN duplicate_keys d USING(_p0_source,_p0_row) '
                   'LEFT JOIN source_repeat_keys r USING(_p0_source,_p0_row)')
        expressions.update(date='try_cast(ordered_on AS DATE)', buyer=text('store_no'), product=text('item_no'),
            order_id="'store-day:' || store_no || ':' || ordered_on", order_kind=lit('store_day_proxy'),
            quantity=num('sales_bottles'), price_paid=f"{num('sales_dollars')}/nullif({num('sales_bottles')},0)",
            amount=num('sales_dollars'), posted_price=num('state_bottle_retail'), pack_size=num('pack'),
            channel=lit('state_wholesale'), product_group=text('category_code'), vendor=text('vendor_number'),
            native_order_id=text('invoice_id'), title=text('im_desc'))
        returns = "starts_with(invoice_id,'RINV') OR try_cast(sales_bottles AS DOUBLE)<0"
        nonpurchase = 'false'
        flags += [("try_cast(ordered_on AS DATE)>=DATE '2025-11-01'", 'late_2025_rounding_risk'),
                  ("try_cast(state_bottle_retail AS DOUBLE) IS NULL", 'posted_price_unobserved')]
    elif market == 'online_retail_ii':
        lookup = {c.lower().replace(' ', ''): c for c in cols}
        inv = lookup.get('invoice', lookup.get('invoiceno'))
        stock = lookup['stockcode']
        price = lookup.get('price', lookup.get('unitprice'))
        customer = lookup.get('customerid', lookup.get('customer'))
        dt = lookup['invoicedate']
        sheet = next((c for c in cols if 'sheet' in c.lower()), None)
        body = ','.join(q(c) for c in cols if c != sheet)
        if sheet:
            db.execute(f'CREATE OR REPLACE TEMP TABLE occurrence AS SELECT *, row_number() OVER '
                f'(PARTITION BY {body},{q(sheet)} ORDER BY _p0_row) AS _occ, '
                f'count(*) OVER(PARTITION BY {body},{q(sheet)}) AS _source_repeat_count FROM raw')
            dup = f'row_number() OVER (PARTITION BY {body},_occ ORDER BY {q(sheet)},_p0_row)>1'
            db.execute(f'CREATE OR REPLACE TEMP TABLE work AS SELECT *, {dup} AS duplicate_artifact FROM occurrence')
        else:
            repeated_source_rows(db,original)
            flags.append(('true', 'sheet_provenance_unavailable'))
        expressions.update(date=f'try_cast({q(dt)} AS DATE)', buyer=text(customer), product=text(stock),
            order_id=text(inv), order_kind=lit('recorded_invoice'), quantity=num('Quantity'),
            price_paid=num(price), amount=f"{num('Quantity')}*{num(price)}",
            channel=f"CASE WHEN {text(customer)} IS NULL THEN 'unidentified_customer' ELSE 'identified_customer' END",
            native_order_id=text(inv), title=text(lookup['description']))
        returns = f"starts_with(upper(cast({q(inv)} AS VARCHAR)),'C') OR {num('Quantity')}<0"
        nonpurchase = f"starts_with(upper(cast({q(inv)} AS VARCHAR)),'A') OR upper(cast({q(stock)} AS VARCHAR)) IN ('POST','DOT','M','D','C2','BANK CHARGES','AMAZONFEE','S','B','CRUK','PADS','ADJUST','ADJUST2','TEST001','TEST002')"
        flags += [(f'{text(customer)} IS NULL', 'buyer_unobserved'), ('true', 'posted_schedule_unobserved')]
        flags.append((f"NOT regexp_full_match(cast({q(stock)} AS VARCHAR),'[0-9]{{5}}[A-Za-z]{{0,2}}')", 'nonstandard_stock_code_review'))
    elif market == 'austin':
        repeated_source_rows(db,original)
        expressions.update(date='try_cast(award_date AS DATE)', buyer="nullif(regexp_extract(purchase_order,'^[A-Z]{2}([0-9]{4})',1),'')",
            product=text('commodity'), order_id=text('purchase_order'), order_kind=lit('recorded_purchase_order'),
            quantity=num('quantity'), price_paid=num('unit_price'), amount=num('itm_tot_am'),
            channel="left(purchase_order,2)", product_group=text('commodity'), vendor=text('vendor_code'),
            native_order_id=text('purchase_order'), title=text('extended_description'))
        expressions['raw_department_segment']='substr(purchase_order,3,4)'
        if 'unit_of_measure' in cols: expressions['quantity_unit']=text('unit_of_measure')
        expressions['buyer_pattern']="CASE WHEN regexp_matches(purchase_order,'^[A-Z]{2}[0-9]{4}') THEN 'numeric_prefix' ELSE 'legacy_or_unrecognized' END"
        zero_pair=f"{num('quantity')}=0 AND {num('unit_price')}=0 AND {num('itm_tot_am')}>0"
        expressions['quantity_recorded']=num('quantity')
        expressions['price_recorded']=num('unit_price')
        expressions['quantity']=f"CASE WHEN {zero_pair} THEN NULL ELSE {num('quantity')} END"
        expressions['price_paid']=f"CASE WHEN {zero_pair} THEN NULL ELSE {num('unit_price')} END"
        returns = f"{num('itm_tot_am')}<0 OR {num('quantity')}<0"
        nonpurchase = 'false'
        flags += [(f"{num('quantity')} IS NULL OR {num('unit_price')} IS NULL OR ({zero_pair})", 'amount_only'),
                  (zero_pair,'zero_pair_with_positive_amount_normalized_to_missing'),
                  ("NOT regexp_matches(purchase_order,'^[A-Z]{2}[0-9]{4}')",'legacy_department_segment_unparsed'),
                  ('true', 'buyer_is_unconfirmed_department_code'), ('true', 'product_is_commodity_group')]
    else:
        repeated_source_rows(db,original)
        expressions.update(date=f'try_cast({q("Order Date")} AS DATE)', buyer=text('Survey ResponseID'),
            product=text('ASIN/ISBN (Product Code)'), order_id='NULL::VARCHAR', order_kind=lit('unobserved'),
            quantity=num('Quantity'), price_paid=num('Purchase Price Per Unit'),
            amount=f"{num('Quantity')}*{num('Purchase Price Per Unit')}", channel=lit('amazon'),
            product_group=text('Category'), native_order_id='NULL::VARCHAR', title=text('Title'))
        returns = f"{num('Quantity')}<0 OR {num('Purchase Price Per Unit')}<0"
        nonpurchase = 'false'
        flags += [('true', 'order_id_unobserved'), ('true', 'pack_size_unverified')]
        flags.append((f"contains({q('Title')},'�')",'title_contains_replacement_character'))
    flags += [(f"{expressions['buyer']} IS NULL", 'missing_buyer'),
              (f"{expressions['product']} IS NULL", 'missing_product'),
              ('_source_repeat_count>1','within_source_repeat_candidate')]
    expressions['source_repeat_count']='_source_repeat_count'
    db.execute('CREATE OR REPLACE TEMP TABLE normalized AS SELECT ' +
        ','.join(f'{v} AS {q(k)}' for k, v in expressions.items()) +
        ', duplicate_artifact, (' + returns + ') AS is_return, (' + nonpurchase + ') AS is_nonpurchase, ' +
        "concat_ws(';'," + ','.join(f'CASE WHEN {cond} THEN {lit(label)} END' for cond, label in flags) +
        ') AS flags FROM work')
    invalid = 'date IS NULL OR product IS NULL OR amount IS NULL OR NOT isfinite(amount) OR amount<=0'
    if market != 'austin':
        invalid += ' OR quantity IS NULL OR quantity<=0 OR NOT isfinite(quantity) OR price_paid IS NULL OR price_paid<=0 OR NOT isfinite(price_paid)'
    else:
        invalid += ' OR (quantity IS NOT NULL AND (quantity<=0 OR NOT isfinite(quantity))) OR (price_paid IS NOT NULL AND (price_paid<=0 OR NOT isfinite(price_paid))) OR order_id IS NULL'
    db.execute('CREATE OR REPLACE TEMP TABLE classified AS SELECT *, CASE WHEN duplicate_artifact THEN '
               "'duplicate_artifact' WHEN is_return THEN 'return_or_cancellation' WHEN is_nonpurchase THEN 'nonmerchandise_or_adjustment' "
               f"WHEN {invalid} THEN 'invalid_or_nonpositive' ELSE 'purchase' END AS disposition FROM normalized")
    # Quarantine complete invoices that contradict the one-buyer/one-date order definition.
    if market in ('austin', 'online_retail_ii'):
        db.execute("CREATE OR REPLACE TEMP TABLE conflicts AS SELECT order_id FROM classified WHERE disposition='purchase' "
                   'AND order_id IS NOT NULL GROUP BY 1 HAVING count(DISTINCT buyer)>1 OR count(DISTINCT date)>1')
        db.execute("UPDATE classified SET disposition='order_identity_conflict' WHERE disposition='purchase' AND order_id IN (SELECT order_id FROM conflicts)")


def lines(markets=MARKETS):
    db = connect()
    waterfalls = [r for r in read_csv(OUT/'waterfall.csv') if r['market'] not in markets] if (OUT/'waterfall.csv').exists() else []
    checks = [r for r in read_csv(OUT/'reconciliation.csv') if r['market'] not in markets] if (OUT/'reconciliation.csv').exists() else []
    changes=[]
    for market in markets:
        log('normalize ' + market)
        normalize(db, market)
        directory = LINES / market
        export(db, "SELECT * FROM classified WHERE disposition='purchase'", directory / 'verified.parquet')
        export(db, "SELECT * FROM classified WHERE disposition<>'purchase'", directory / 'set_aside.parquet')
        counts = dict(db.execute('SELECT disposition,count(*) FROM classified GROUP BY 1').fetchall())
        raw = sum(counts.values())
        remaining = raw
        reasons = {'duplicate_artifact':'Exact cross-part or cross-sheet copy; within-source multiplicity preserved.',
            'return_or_cancellation':'Negative transaction or explicit cancellation prefix; retained separately.',
            'nonmerchandise_or_adjustment':'Nonstandard merchandise code or bad-debt prefix; retained for review.',
            'invalid_or_nonpositive':'Unparseable required date/value or nonpositive purchase value; retained for review.',
            'order_identity_conflict':'Recorded order spans multiple buyers or dates; quarantine the complete order.'}
        waterfalls.append(dict(market=market,step='raw',rows_set_aside=0,rows_remaining=raw,reason='Faithful rows'))
        for step in reasons:
            n = counts.get(step,0)
            remaining -= n
            waterfalls.append(dict(market=market,step=step,rows_set_aside=n,rows_remaining=remaining,reason=reasons[step]))
        assert remaining == counts.get('purchase',0)
        checks.append(dict(market=market,raw=raw,verified=remaining,set_aside=raw-remaining,reconciles=True))
        if market=='austin':
            n=db.execute("SELECT count(*) FROM classified WHERE contains(flags,'zero_pair_with_positive_amount_normalized_to_missing')").fetchone()[0]
            changes.append(dict(market=market,rule='zero_quantity_and_price_with_positive_amount',rows_changed=n,
                reason='Both zeros cannot describe a positive-value line; retain recorded zeros, normalize unavailable physical units to null, keep amount for thresholds.'))
        log(f'{market}: {raw:,} raw = {remaining:,} purchases + {raw-remaining:,} set aside')
        write_csv(OUT / 'waterfall.csv', waterfalls)
        write_csv(OUT / 'reconciliation.csv', checks)
    if changes: write_csv(OUT/'normalization_changes.csv',changes)
    db.close()


def verified_view(db, market):
    db.execute('CREATE OR REPLACE VIEW v AS SELECT * FROM read_parquet(' + lit(LINES / market / 'verified.parquet') + ')')


def facts():
    db = connect()
    facts_out = []
    evidence = []
    def add(market, fact, plan, value, method, n=None):
        changed='NOT_IDENTIFIED' if value is None else 'NO_BASELINE' if plan=='' else 'YES' if abs(float(value)-float(plan))>(0 if isinstance(plan,int) else .005) else 'NO_AT_PLAN_PRECISION'
        facts_out.append(dict(market=market,fact=fact,plan_value=plan,recomputed_value=value,
            changed=changed,
            method=method,observations=n,claim_level='NOT ESTABLISHED' if value is None else 'CONSISTENT-WITH'))
    for market in MARKETS:
        log('facts '+market)
        verified_view(db, market)
        export(db, 'SELECT year(date) AS year, count(*) AS rows, count(DISTINCT buyer) AS buyers, count(DISTINCT product) AS products FROM v GROUP BY 1 ORDER BY 1', OUT / (market + '_coverage.csv'))
        cols = parquet_view(db, market)
        n = db.execute('SELECT count(*) FROM raw').fetchone()[0]
        # Raw exact repetition is evidence only: no assumption that an identical row is an artifact.
        original = ','.join(q(c) for c in cols)
        if market=='iowa':
            repeats=0
            for year in range(2021,2026):
                repeats+=db.execute(f"SELECT count(*)-count(DISTINCT sha256(to_json(row({original})))) FROM raw WHERE starts_with(_p0_source,'iowa/iowa{year}.zip::')").fetchone()[0]
        else:
            repeats = db.execute(f'SELECT sum(n-1) FROM (SELECT count(*) n FROM raw GROUP BY {original} HAVING count(*)>1)').fetchone()[0] or 0
        evidence.append(dict(market=market,check='raw_exact_repeated_rows',value=repeats,denominator=n,
                             interpretation='Duplicate candidates; only demonstrated cross-source copies removed.'))
        if market in ('iowa','online_retail_ii'):
            median, orders = db.execute('SELECT median(n),count(*) FROM (SELECT order_id,count(DISTINCT product) n FROM v GROUP BY 1)').fetchone()
            add(market,'median_products_per_order',24 if market=='iowa' else 15,median,
                'Distinct products per store-day proxy (Iowa) or recorded invoice (retail); purchase lines only.', orders)
            db.execute('CREATE OR REPLACE TEMP TABLE days AS SELECT DISTINCT buyer,date FROM v WHERE buyer IS NOT NULL')
            gaps = records(db,"SELECT count(*) AS gaps, avg((gap=7)::INT) AS exactly_7, avg((gap%7=0)::INT) AS multiple_7 FROM "
                '(SELECT date-lag(date) OVER (PARTITION BY buyer ORDER BY date) AS gap FROM days) WHERE gap>0')[0]
            for k in ('exactly_7','multiple_7'):
                add(market,'store_order_gap_share_'+k,0.53 if k=='exactly_7' and market=='iowa' else '',gaps[k],
                    'All positive gaps between distinct buyer purchase days; no balanced-spell restriction.',gaps['gaps'])
            db.execute('CREATE OR REPLACE TEMP TABLE annual AS SELECT buyer,product,year(date) AS year, '
                'sum(quantity) AS usage, sum(quantity)/count(DISTINCT date) AS order_size, count(DISTINCT date) AS days '
                'FROM v WHERE buyer IS NOT NULL GROUP BY 1,2,3')
            value,nobs = db.execute('SELECT regr_slope(ln(order_size),ln(usage)),count(*) FROM annual WHERE usage>0 AND order_size>0').fetchone()
            add(market,'same_year_order_size_usage_slope',0.54 if market=='iowa' else 0.81,value,
                'Pooled OLS log(mean bottles/items per product purchase day) on log(annual purchased quantity); intercept, no fixed effects; purchase proxy, not consumption.',nobs)
            value,nobs = db.execute('SELECT regr_slope(ln(a.order_size),ln(b.usage)),count(*) FROM annual a JOIN annual b '
                'ON a.buyer=b.buyer AND a.product=b.product AND a.year=b.year+1 WHERE a.order_size>0 AND b.usage>0').fetchone()
            add(market,'previous_year_usage_slope',0.38 if market=='iowa' else 0.55,value,'Same pooled OLS, regressor is previous calendar year quantity; incomplete boundary years retained and disclosed.',nobs)
            if market=='iowa':
                value,nobs = db.execute('SELECT covar_samp(ln(a.order_size),ln(c.usage))/nullif(covar_samp(ln(b.usage),ln(c.usage)),0),count(*) '
                    'FROM annual a JOIN annual b ON a.buyer=b.buyer AND a.product=b.product AND a.year=b.year+1 '
                    'JOIN annual c ON a.buyer=c.buyer AND a.product=c.product AND a.year=c.year+2 '
                    'WHERE a.order_size>0 AND b.usage>0 AND c.usage>0').fetchone()
                add(market,'previous_year_usage_IV_slope',0.48,value,'Just-identified pooled IV covariance ratio, instrument log(quantity t-2); exclusion restriction unverified; descriptive only.',nobs)
            value,nobs=db.execute('WITH daily AS (SELECT buyer,product,date,sum(quantity) quantity FROM v WHERE buyer IS NOT NULL GROUP BY 1,2,3), '
                'g AS (SELECT *,lead(date) OVER(PARTITION BY buyer,product ORDER BY date)-date AS gap FROM daily) '
                'SELECT regr_slope(ln(quantity),ln(gap)),count(*) FROM g WHERE gap>0 AND quantity>0').fetchone()
            add(market,'order_size_next_gap_slope',0.38 if market=='iowa' else 0.13,value,'Pooled log(quantity per buyer-product-day) on log(days until next purchase of same product); positive uncensored next gaps only, no fixed effects.',nobs)
            # A paid-price mode is explicitly a diagnostic, never relabelled as a posted schedule.
            db.execute('CREATE OR REPLACE TEMP TABLE modes AS SELECT product,date_trunc(\'month\',date)::DATE AS month, '
                'round(price_paid,4) AS price,count(*) AS n FROM v GROUP BY 1,2,3')
            db.execute('CREATE OR REPLACE TEMP TABLE monthly_mode AS SELECT * FROM modes QUALIFY row_number() OVER '
                '(PARTITION BY product,month ORDER BY n DESC,price)=1')
            export(db,'SELECT product,month,price,n FROM monthly_mode ORDER BY product,month', OUT / (market+'_paid_price_modes.csv'))
            add(market,'posted_product_month_price_change_share',0.023 if market=='online_retail_ii' else '',None,
                'NOT IDENTIFIED from transactions alone. Paid unit-price modes are available separately; schedule recovery belongs to Phase 2.')
            if market=='iowa':
                export(db,"WITH x AS (SELECT *,lag(price) OVER(PARTITION BY product ORDER BY month) prev,lag(month) OVER(PARTITION BY product ORDER BY month) prev_month FROM monthly_mode) "
                    "SELECT month(month) calendar_month,count(*) eligible_item_months,avg((price>prev+0.005)::INT) price_rise_share FROM x "
                    "WHERE date_diff('month',prev_month,month)=1 GROUP BY 1 ORDER BY 1", OUT / 'iowa_price_rises_paid_proxy.csv')
                export(db,"SELECT strftime(date,'%Y-%m') AS month,count(*) AS rows,avg((posted_price IS NULL)::INT) posted_missing_share," 
                    'avg((abs(amount-round(amount))<1e-8)::INT) whole_dollar_share FROM v GROUP BY 1 ORDER BY 1',OUT/'iowa_format_changes.csv')
                export(db,'SELECT dayofweek(date) AS weekday,count(*) AS rows FROM v GROUP BY 1 ORDER BY 1',OUT/'iowa_weekdays.csv')
                export(db,"SELECT product,date_trunc('month',date)::DATE AS month,quantity%pack_size=0 AS full_case,count(*) AS rows,median(price_paid) AS median_paid_price "
                    'FROM v WHERE pack_size>0 GROUP BY 1,2,3',OUT/'iowa_case_price_diagnostic.csv')
        if market=='austin':
            r=records(db,'SELECT count(*) AS lines,count(DISTINCT order_id) AS orders,count(DISTINCT buyer) AS departments,count(DISTINCT vendor) AS vendors FROM v')[0]
            for k,p in [('lines',68546),('orders',37655),('departments',45),('vendors',2133)]:
                add(market,k,p,r[k],'Verified positive-amount purchase lines; department is unconfirmed four-digit order-code proxy.')
            db.execute('CREATE OR REPLACE TEMP TABLE orders AS SELECT order_id,min(date) AS date,min(channel) AS channel,sum(amount) AS amount FROM v GROUP BY 1')
            export(db,'WITH thresholds AS (SELECT unnest([3000,4000,5000,10000,50000,78000,100000]) threshold) '
                'SELECT year(date)+(month(date)>=10)::INT fiscal_year,channel,threshold,'
                'count(*) FILTER(WHERE amount>=threshold*0.95 AND amount<threshold) below_5pct,'
                'count(*) FILTER(WHERE amount=threshold) at_threshold,'
                'count(*) FILTER(WHERE amount>threshold AND amount<=threshold*1.05) above_5pct '
                'FROM orders CROSS JOIN thresholds GROUP BY 1,2,3 ORDER BY 1,2,3',OUT/'austin_threshold_counts.csv')
            export(db,'SELECT channel,count(*) AS orders,max(amount) AS max_order_amount,count(*) FILTER(WHERE amount>5000) AS above_5000 FROM orders GROUP BY 1',OUT/'austin_channel_totals.csv')
            export(db,"SELECT CASE WHEN date<DATE '2025-09-01' THEN 'before_2025_09_01' ELSE 'from_2025_09_01' END period,channel," 
                'floor(amount/1000)*1000 AS amount_bin,count(*) AS orders FROM orders WHERE amount BETWEEN 40000 AND 110000 GROUP BY 1,2,3 ORDER BY 1,2,3',OUT/'austin_threshold_change_counts.csv')
        if market=='amazon':
            survey_cols=parquet_view(db,market,'survey')
            export(db,'SELECT '+q('Survey ResponseID')+' AS buyer,count(*) AS rows FROM raw GROUP BY 1 HAVING count(*)<>1',OUT/'amazon_survey_duplicate_ids.csv')
            export(db,'SELECT DISTINCT '+q('Survey ResponseID')+' buyer FROM raw EXCEPT SELECT DISTINCT buyer FROM v',OUT/'amazon_survey_without_purchases.csv')
    write_csv(OUT/'plan_facts.csv',facts_out)
    write_csv(OUT/'problems.csv',evidence)
    db.close()


def cards():
    CARDS.mkdir(parents=True,exist_ok=True)
    meanings = json.loads((ROOT/'docs/phase0_field_meanings.json').read_text(encoding='utf-8'))
    with (RAW/'amazon/fields.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in list(csv.reader(f))[1:]:
            if len(row)==2:
                meanings['amazon'][row[0]]='Survey response to: '+row[1]+'; categorical text, no numeric imputation.'
    inv=read_csv(OUT/'raw_inventory.csv')
    water=read_csv(OUT/'waterfall.csv')
    schema=read_csv(OUT/'raw_columns.csv')
    unresolved=[]
    semantics={
        'iowa': 'A row is a state wholesale invoice line. Buyer=store number; product=item number. Order=store-day proxy, since native invoice granularity changes. Quantity=bottles; paid price=sales dollars/bottles. Recorded state retail is retained when present; not filled from paid prices. Case pack is bottles/case. Exact overlap copies across parts are set aside, with within-part multiplicity retained.',
        'austin': 'A row is a purchase-order commodity line. Order=purchase_order; buyer=four-digit department-code proxy (UNCONFIRMED). Product=commodity group, not a unique SKU. Amount-only purchases remain usable for order totals; unit price and quantity stay null when missing. Units can differ across lines. Vendor=vendor_code. Contract delivery orders are a chosen channel, not a control group.',
        'online_retail_ii': 'A row is an invoice product line. Order=recorded invoice; buyer=recorded customer when available. Missing IDs are unidentified customers, not verified guests or a verified price list. Quantity=items, price=recorded paid unit price. Posted quantity schedules are unobserved. Within-sheet exact repeats remain flagged as candidates; only cross-sheet copies, if sheet provenance exists, are set aside. Nonstandard stock codes are retained separately for review, not conclusively declared non-products.',
        'amazon': 'A row is a reported purchase line, not an order. No order identifier exists; no date-based order is invented. Buyer=survey response ID; product=ASIN/ISBN. Quantity=listing units, paid price=price per listing unit. Physical units and pack size require audited title parsing. Exact repeats are retained because no order ID proves duplication. Survey is auxiliary household data; fields.csv supplies survey question wording. Purchases elsewhere are unobserved.'}
    for market in MARKETS:
        parts=['# '+market+' — fresh Phase 0 audit','',semantics[market],'',
            'Claim level: CONSISTENT-WITH for record semantics; no causal or consumption claims.',
            '', '## Provenance','',
            'Only user-supplied raw files were used. SHA-256 checks and exact per-member counts are in [raw inventory](../../../results/p0/restart/raw_inventory.csv). File modification times are not authenticated download dates. Original download dates: UNCONFIRMED.',
            '', 'See [sources and institutional rules](../../phase0_sources.md) for source sections, licence status and unconfirmed facts.',
            '', '## Field dictionary','', '| Field | Type as read | Meaning |','|---|---|---|']
        seen=set()
        for r in schema:
            if r['market']!=market or r['column'] in seen: continue
            c=r['column'];seen.add(c)
            meaning=meanings.get(market,{}).get(c)
            if not meaning:
                meaning='UNCONFIRMED field meaning; retained verbatim. See supplied fields.csv for survey wording.'
                unresolved.append(dict(market=market,column=c))
            parts.append('| '+c.replace('|','\\|')+' | '+r['raw_type']+' | '+' '.join(meaning.split()).replace('|','\\|')+' |')
        parts += ['', '## Cleaning waterfall','', '| Step | Set aside | Remaining | Reason |','|---|---:|---:|---|']
        for r in water:
            if r['market']==market:
                parts.append(f"| {r['step']} | {r['rows_set_aside']} | {r['rows_remaining']} | {r['reason']} |")
        parts += ['', '## Evidence and limits','',
            f'All columns have missingness, parse-failure counts, zero/negative counts, ranges, top values and monthly profiles in `results/p0/restart/{market}*`. Auxiliary tables have separate profiles. `*_coverage.csv` reports date coverage.',
            '', 'Lineage fields identify the immutable source and one-based raw row. Every raw transaction is in exactly one of verified.parquet or set_aside.parquet. Problems are preserved as flags or named dispositions. Never interpret the table name “verified” as verification of posted prices, inventory, product identity or a structural model.',
            '', 'Read `plan_facts.csv` methods before comparing old numbers: earlier sample definitions were unspecified. Boundary years, short spells and survival selection can change descriptive slopes. No confidence intervals or causal claims are made at this gate.']
        if market=='amazon':
            parts += ['', '## Pack matching', '', 'See amazon_pack_coverage.csv and amazon_pack_audit.csv. Proposed matches are candidates only. Human/title-level review status is recorded explicitly; a blank review never counts as correct. No pack-family elasticity may be estimated until the audit is adjudicated.']
        (CARDS/(market+'.md')).write_text('\n'.join(parts)+'\n',encoding='utf-8')
    write_csv(OUT/'unconfirmed_fields.csv',unresolved,['market','column'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['inventory','profile','lines','facts','cards','all'])
    parser.add_argument('--market',choices=MARKETS,help='Restrict a lines rebuild to one market; keep other waterfall entries.')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    stages={'inventory':inventory,'profile':profile,'lines':lines,'facts':facts,'cards':cards}
    for name,fn in stages.items():
        if args.stage in (name,'all'):
            log('START '+name);t=time.monotonic()
            if name=='lines' and args.market: lines((args.market,))
            else: fn()
            log(f'END {name} ({time.monotonic()-t:.1f}s)')


if __name__=='__main__':
    main()

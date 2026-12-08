"""Small production-artifact checks: frozen cost queries and saved line accounting."""
import csv
import hashlib
import json

import phase2_data as data
from phase2_schedule import FrozenMenus,total_cost,quote,pack_basket_cost


def main():
    manifest=json.loads((data.OUT/'run_manifest.json').read_text())
    if manifest['status']!='PASS':
        raise RuntimeError('Production build is not PASS.')
    for name,digest in manifest['code_sha256'].items():
        if hashlib.sha256((data.ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Builder changed since the saved run: '+name)
    with (data.OUT/'cycle_summary.csv').open(newline='',encoding='utf-8') as source:
        cycle_lines={r['market']:int(r['lines']) for r in csv.DictReader(source)}
    entity_lines={r['market']:r['lines'] for r in json.loads((data.OUT/'entity_counts.json').read_text())}
    if cycle_lines!=entity_lines:
        raise RuntimeError('Cycle line totals do not match entity line totals.')
    db=data.connect()
    store=FrozenMenus(db,data.OUT/'frozen_menu.json')
    examples=[]
    for kind in ('flat','all_units','incremental','pack'):
        row=db.execute('SELECT schedule_key FROM frozen_schedules WHERE model=? ORDER BY lines DESC LIMIT 1',[kind]).fetchone()
        if row is None:
            raise RuntimeError('No production menu example of '+kind)
        menu=store.get(row[0]);quantity=menu['packs'][0]['quantity'] if kind=='pack' else menu['q_min']
        result=quote(menu,quantity)
        if result['cost']<=0 or result['extrapolated']:
            raise RuntimeError('Invalid supported frozen quote.')
        if kind=='pack' and abs(pack_basket_cost(menu,{quantity:2})-2*result['cost'])>1e-8:
            raise RuntimeError('Pack basket quotation failed.')
        examples.append(dict(schedule_key=row[0],kind=kind,quantity=quantity,cost=result['cost']))
    unresolved=db.execute("SELECT schedule_key FROM frozen_schedules WHERE model='unresolved' LIMIT 1").fetchone()
    rejected=False
    if unresolved:
        try:
            total_cost(store.get(unresolved[0]),1)
        except ValueError:
            rejected=True
        if not rejected:
            raise RuntimeError('An unresolved menu produced a price quote.')
    db.close()
    data.dump(data.OUT/'build_smoke.json',dict(status='PASS',cycle_line_totals=cycle_lines,
        source_hashes_match=True,frozen_checksum_matches=True,cost_examples=examples,unresolved_quote_rejected=rejected))
    print('Frozen-menu cost API and line accounting: PASS')


if __name__=='__main__':main()

"""Read-only frozen Phase2 menu lookup; preserve every tier and pack listing."""
import argparse,hashlib,json
from pathlib import Path
import duckdb

def verify(source,pointer):
    data=Path(pointer).read_bytes()
    if data.startswith(b'version https://git-lfs.github.com/spec/v1'):
        lines=data.decode().splitlines();expected=next(x.split(':',1)[1] for x in lines if x.startswith('oid sha256:'))
    else:expected=hashlib.sha256(data).hexdigest()
    digest=hashlib.sha256()
    with Path(source).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):digest.update(chunk)
    if digest.hexdigest()!=expected:raise ValueError('Frozen menu artifact hash does not match the committed object.')
    return expected

def menu_record(row):
    if row['model']=='unresolved':raise ValueError('Unresolved frozen menu stays flagged; inference unavailable.')
    result={k:row[k] for k in ('model','base_price','breaks','discounts','packs','status','schedule_key')}
    result['source']='FROZEN_PHASE2'
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True);args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    digest=verify(args.source,root/'data/processed/phase2/schedules.parquet')
    connection=duckdb.connect();connection.execute('SET threads=1')
    connection.read_parquet(args.source).create_view('frozen')
    samples=[]
    for kind in ('all_units','incremental','pack'):
        cursor=connection.execute('SELECT * FROM frozen WHERE model=? ORDER BY array_length(breaks) DESC NULLS LAST,array_length(packs) DESC NULLS LAST LIMIT 1',[kind]);row=cursor.fetchone()
        if row is None:continue
        values=dict(zip([d[0] for d in cursor.description],row));menu=menu_record(values)
        assert menu['breaks']==values['breaks'] and menu['discounts']==values['discounts'] and menu['packs']==values['packs']
        samples.append(dict(market=values['market'],product=values['product'],month=str(values['month'])[:7],menu=menu))
    result=dict(status='PASS',scope='Actual frozen artifact integrity and lossless menu-field adapter check; no market inference',sha256=digest,samples=samples)
    out=root/'results/p5';out.mkdir(exist_ok=True,parents=True);(out/'frozen_menu_cpu.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()

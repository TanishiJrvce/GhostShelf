"""Read-only real Iowa adapter sample; refuses unsupported posterior claims."""
import argparse,json,time
from datetime import date
from pathlib import Path
import duckdb
from phase5_history_adapter import buyer_history
from phase5_decoder_interface import attach_frozen_menus
from phase5_frozen_menu_store import verify,menu_record

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',required=True);args=ap.parse_args()
    root=Path(__file__).resolve().parents[1];source=Path(args.data_root);start=time.perf_counter()
    lines=source/'data/lines/restart/iowa/verified.parquet';menus=source/'data/processed/phase2/schedules.parquet'
    hashes=dict(lines=verify(lines,root/'data/lines/restart/iowa/verified.parquet'),menus=verify(menus,root/'data/processed/phase2/schedules.parquet'))
    c=duckdb.connect();c.execute('SET threads=1');c.read_parquet(str(lines)).create_view('lines');c.read_parquet(str(menus)).create_view('menus')
    buyers=[r[0] for r in c.execute("SELECT DISTINCT buyer FROM lines WHERE date BETWEEN DATE '2025-07-07' AND DATE '2025-07-27' AND buyer IS NOT NULL ORDER BY buyer LIMIT 3").fetchall()]
    out=root/'results/p5/iowa_adapter_dry';out.mkdir(parents=True,exist_ok=True);results=[]
    for buyer in buyers:
        cursor=c.execute("SELECT * FROM lines WHERE buyer=? AND date BETWEEN DATE '2025-07-07' AND DATE '2025-07-27' ORDER BY date,line_id",[buyer]);names=[v[0] for v in cursor.description];rows=[dict(zip(names,r)) for r in cursor.fetchall()]
        for row in rows:row['product']='iowa:product:'+row['product']
        h=buyer_history(rows,'2025-07-07','2025-07-27');lookup={};missing=[];unresolved=[]
        for product in h['products']:
            cursor=c.execute("SELECT * FROM menus WHERE market='iowa' AND product=? AND month=DATE '2025-07-01'",[product['product']]);fields=[d[0] for d in cursor.description];found=cursor.fetchall()
            if len(found)!=1:missing.append(dict(product=product['product'],matching_menus=len(found)));continue
            row=dict(zip(fields,found[0]))
            if row['model']=='unresolved':unresolved.append(product['product']);continue
            lookup[('iowa',product['product'],'2025-07')]=menu_record(row)
        if not missing and not unresolved:h=attach_frozen_menus(h,lookup)
        else:h['menu_resolution']='BLOCKED_MISSING_AMBIGUOUS_OR_UNRESOLVED'
        h['inference_ready']=False
        blockers=['Real-market capacity/grid and nuisance-cost priors not configured or validated','Complete posted-price calendar/expectation mapping not yet implemented','Frozen scalable neural decoder unavailable; exact backend supports only small configured baskets']
        if missing:blockers.append('Missing or ambiguous frozen menus')
        if unresolved:blockers.append('Unresolved frozen menus')
        if h['return_events']:blockers.append('Return stock-flow likelihood not yet implemented')
        report=dict(buyer=buyer,input_rows=len(rows),accounted_rows=h['accounted_rows'],products=len(h['products']),weeks=h['weeks'],positive_purchase_total=sum(sum(x) for x in h['recorded_purchase_quantities']),
                    returns=len(h['return_events']),posted_price_observations=len(h['posted_price_observations']),menu_resolution=h['menu_resolution'],missing_menus=missing,unresolved_menus=unresolved,
                    posteriors_produced=False,blockers=blockers)
        (out/f'buyer_{buyer}.json').write_text(json.dumps(h,indent=2));results.append(report)
    result=dict(status='ADAPTER_DRY_COMPLETE_INFERENCE_NOT_READY',scope='Three deterministic Iowa store samples; full recorded baskets in three complete observed weeks; no product trimming, paid-price substitution, imputation or economic claims',input_sha256=hashes,stores=results,seconds=time.perf_counter()-start)
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()

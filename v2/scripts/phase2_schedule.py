"""Frozen menu cost API. Pure Python; fitting and later behaviour models stay separate."""
import hashlib
import json
import math
from pathlib import Path


def total_cost(menu, quantity):
    if quantity < 0 or not math.isfinite(quantity):
        raise ValueError('Quantity must be finite and nonnegative.')
    if quantity == 0:
        return 0.
    if menu['model']=='unresolved':
        raise ValueError('This product/month menu is unresolved: '+menu.get('status','unexplained price heterogeneity'))
    if menu['model']=='pack':
        choices=[p['cost'] for p in menu['packs'] if abs(p['quantity']-quantity)<1e-8]
        if not choices:
            raise ValueError('Quantity is not an observed pack alternative; choose a listing or a basket of listings.')
        return min(choices)
    if menu['model']=='incremental':
        return menu['base_price']*quantity-sum(d*max(quantity-b,0) for b,d in zip(menu['breaks'],menu['discounts']))
    unit=menu['base_price']-sum(d for b,d in zip(menu['breaks'],menu['discounts']) if quantity>=b)
    return quantity*unit


def quote(menu,quantity):
    return dict(cost=total_cost(menu,quantity),quantity=quantity,
        extrapolated=quantity!=0 and not menu['q_min']<=quantity<=menu['q_max'],
        provenance=menu.get('status','INFERRED_TRANSACTION_SCHEDULE'))


def pack_basket_cost(menu,choices):
    """choices is {physical items per listing: number of purchased listings}."""
    if menu['model']!='pack':
        raise ValueError('This menu is not a discrete pack listing menu.')
    if any(count<0 or int(count)!=count for count in choices.values()):
        raise ValueError('Listing counts must be nonnegative integers.')
    return sum(total_cost(menu,size)*count for size,count in choices.items())


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda:source.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


class FrozenMenus:
    def __init__(self,db,freeze_manifest):
        from phase2_data import literal
        frozen=json.loads(Path(freeze_manifest).read_text(encoding='utf-8'))
        if frozen.get('status')!='FROZEN':
            raise RuntimeError('Menus have not passed their freeze gate.')
        path=Path(frozen['path'])
        if not path.is_absolute():
            path=Path(__file__).resolve().parents[1]/path
        if file_sha256(path)!=frozen['sha256']:
            raise RuntimeError('Frozen menu checksum changed.')
        self.db=db
        self.db.execute('CREATE OR REPLACE VIEW frozen_schedules AS SELECT * FROM read_parquet('+literal(path)+')')

    def get(self,schedule_key):
        result=self.db.execute('SELECT * FROM frozen_schedules WHERE schedule_key=?',[schedule_key])
        row=result.fetchone()
        if row is None:
            raise KeyError('No fitted schedule: '+schedule_key)
        return dict(zip([col[0] for col in result.description],row))

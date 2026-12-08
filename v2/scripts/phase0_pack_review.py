"""Persist the 200 title judgements made in this chat and build an audited subset.

This is an AI-assisted title audit, not independent human or product-page validation.
The digest binds judgements to the actual inspected titles; a different draw fails.
"""
import hashlib
import json
from collections import Counter

from phase0_restart import OUT, LINES, connect, lit, read_csv, write_csv, log
from phase0_packs import parse_pack_strict

DRAW_DIGEST='78c106884527aa3ee5ffc17a1dc571a93851fa7c4c2ba3354ca39a5061c126a5'
UNCERTAIN={
    50:'Colored-pencil assortments may change colors, rather than repeat identical units.',
    51:'No manufacturer or product model identifies these otherwise generic cotton-swab titles.',
    52:'Day/night combo composition is not specified for each count.',
    62:'Colored Candy Pop pen assortment composition is not stated.',
    67:'Four patch sizes; size composition at each count is not stated.',
    68:'Generic eraser sponges lack manufacturer/model identity.',
    69:'Variety-flavor proportions are not stated.',
    77:'Baby apparel titles omit size and color; distinct ASINs can be size variants.',
    82:'Decorative pumpkins do not specify size/composition consistently enough.',
    90:'Assorted styles/colors; composition by pack is not established.',
    94:'Variety containers may change size mix instead of only count.',
    100:'Cat-treat package mass is absent; equal pack contents are unconfirmed.',
    109:'Multi-colored cups may have different color assortments.',
    116:'Baby apparel titles omit size/color identity.',
    118:'Variety-flavor composition by pack is unconfirmed.',
    125:'Generic eraser sponges lack manufacturer/model identity.',
    129:'Generic eraser sponges lack manufacturer/model identity.',
    135:'Colored scented-pen assortments need not repeat identical units.',
    139:'Generic reusable masks lack manufacturer/model identity.',
    141:'Generic wipes lack manufacturer/model identity.',
    143:'Pots include stakes of unstated number; no manufacturer identity.',
    165:'Respirator titles lack manufacturer/model identity.',
    177:'Storage-bag bundle includes a pump; accessory scaling is unconfirmed.',
    179:'Container volume is unstated; distinct ASINs could differ in size.',
    182:'Toy-duck assortment composition is unstated.',
    193:'Moongel pack bundle contents per inner pack are unstated.'
}
WRONG_FAMILY={
    33:'A three/four-piece whisk set with several sizes does not identify repeated identical whisks.',
    38:'500/800 count is storage capacity, changing box size, not number of purchased boxes.'
}
UNIT_MULTIPLIERS={22:100,27:100,38:0,95:80,189:18}


def main():
    rows=read_csv(OUT/'amazon_pack_audit.csv')
    digest=hashlib.sha256('\n'.join(r['family_id']+'|'+r['variants'] for r in rows).encode()).hexdigest()
    if len(rows)!=200 or digest!=DRAW_DIGEST:
        raise RuntimeError('Title draw differs from inspected sample; do not apply old judgements.')
    for r in rows:
        i=int(r['sample_index'])
        variants=json.loads(r['variants'])
        r.update(same_product='unsure' if i in UNCERTAIN else 'no' if i in WRONG_FAMILY else 'yes',
            units_correct='no' if i in UNIT_MULTIPLIERS else 'unsure' if i==193 else 'yes',
            correct_units=json.dumps({v['asin']:2 if i==38 else v['units']*UNIT_MULTIPLIERS[i] for v in variants}) if i in UNIT_MULTIPLIERS else '',
            reviewer='Codex; explicit title-by-title review; no product-page validation',
            reason=UNCERTAIN.get(i,WRONG_FAMILY.get(i,'Same brand/model, size and attributes in supplied titles; explicit pack/count checked.')))
        if i in (22,27,95,189):
            r['reason']='Inner count in Sgels/ea/Pellets/Infusion Bags was missed; outer pack count alone is not physical-unit count.'
    write_csv(OUT/'amazon_pack_audit.csv',rows)
    approved={r['family_id'] for r in rows if r['same_product']=='yes' and r['units_correct']=='yes'}
    candidates=read_csv(OUT/'amazon_pack_families.csv')
    strict_failures=[]
    for r in candidates:
        units,identity,status=parse_pack_strict(r['title'])
        if units!=int(r['units_per_listing']):
            strict_failures.append(dict(family_id=r['family_id'],product=r['product'],reason=status))
            approved.discard(r['family_id'])
    write_csv(OUT/'amazon_pack_strict_exclusions.csv',strict_failures,['family_id','product','reason'])
    usable=[r for r in candidates if r['family_id'] in approved]
    # Tightening is exclusion based on direct title evidence, not guessed corrections.
    write_csv(OUT/'amazon_pack_families_audited.csv',usable,list(candidates[0]))
    outcomes=Counter((r['same_product'],r['units_correct']) for r in rows)
    summary=[dict(same_product=a,units_correct=b,families=n,share=n/len(rows),
        scope='Initial fixed-seed draw; uncertain is not correct') for (a,b),n in sorted(outcomes.items())]
    write_csv(OUT/'amazon_pack_audit_summary.csv',summary)
    db=connect()
    db.execute('CREATE TEMP TABLE usable(product VARCHAR)')
    db.executemany('INSERT INTO usable VALUES (?)',[(r['product'],) for r in usable])
    p=lit(LINES/'amazon/verified.parquet')
    n,h,matched,mh=db.execute('SELECT count(*),count(DISTINCT buyer),count(*) FILTER(WHERE u.product IS NOT NULL),'
        'count(DISTINCT buyer) FILTER(WHERE u.product IS NOT NULL) FROM read_parquet('+p+') v LEFT JOIN usable u USING(product)').fetchone()
    write_csv(OUT/'amazon_pack_audited_coverage.csv',[dict(purchase_lines=n,households=h,
        eligible_families=len(approved),matched_lines=matched,matched_households=mh,
        line_share=matched/n,household_share=mh/h,scope='Only title-audited yes/yes families; no unreviewed families eligible',
        limitation='This sample was used to tighten selection; retained-sample agreement is not an independent error-rate estimate.')])
    log(f'Pack audit saved: {len(approved)} eligible families out of {len(rows)} inspected')
    db.close()


if __name__=='__main__':main()

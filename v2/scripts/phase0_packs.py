"""Conservative title-only pack candidates; the review is separate from matching."""
import hashlib
import json
import random
import re
from collections import defaultdict

from phase0_restart import OUT, LINES, connect, export, lit, log, write_csv, read_csv

PATTERNS = [
    re.compile(r'\bpack\s+of\s+(\d+)\b', re.I),
    re.compile(r'\b(\d+)\s*[- ]\s*pack\b', re.I),
    re.compile(r'\b(\d+)\s*(?:count|ct)\b', re.I),
]


def parse_pack(title):
    """Only explicit count/pack clauses. Size, dosage and model numbers stay intact.

    Two identical/repeated clauses are ambiguous, not multiplied. A count and an
    outer pack multiply only when the count precedes a parenthesized Pack of N.
    This deliberately sacrifices coverage; rejected examples are reviewable.
    """
    matches = sorted((m.start(),m.end(),int(m.group(1)),i)
                     for i,p in enumerate(PATTERNS) for m in p.finditer(title))
    if not matches:
        return None, None, 'no_explicit_count'
    if any(n<1 or n>10000 for _,_,n,_ in matches):
        return None,None,'implausible_count'
    if len(matches)==1:
        units=matches[0][2]
    elif len(matches)==2 and matches[0][3]==2 and matches[1][3]==0 and re.search(
            r'\(\s*pack\s+of\s+\d+\s*\)',title[matches[1][0]-1:matches[1][1]+2],re.I):
        units=matches[0][2]*matches[1][2]
    else:
        return None,None,'ambiguous_multiple_count_clauses'
    remainder=title
    for start,end,_,_ in reversed(matches):
        remainder=remainder[:start]+remainder[end:]
    remainder=re.sub(r'[\(\[]\s*[\)\]]',' ',remainder)
    remainder=re.sub(r'[^\w.%/]+',' ',remainder.lower())
    remainder=' '.join(remainder.split())
    if len(remainder)<15:
        return None,None,'insufficient_product_identity'
    return units,remainder,'explicit_candidate'


def parse_pack_strict(title):
    """Refuse semantic traps identified in the title audit instead of guessing.

    The initial parser remains reproducible so its errors can be reported. Only
    title-audited matches passing these semantic restrictions can be used later.
    """
    if re.search(r'\bstorage\s+box\b',title,re.I) and re.search(r'\d+\s*count',title,re.I):
        return None,None,'count_may_be_storage_capacity'
    if re.search(r'\b\d+\s*(?:sgels|softgels|caplets|capsules|tablets|ea|pellets|infusion\s+bags)\b',title,re.I):
        return None,None,'inner_count_not_an_explicit_count_clause'
    if re.search(r'\b(?:variety|assorted|assortment|combo|colored|coloured)\b|\b[2-9]\s+sizes\b',title,re.I):
        return None,None,'assortment_composition_unobserved'
    if re.search(r'\b(?:onesies|bodysuits|footed\s+sleep)\b',title,re.I):
        return None,None,'apparel_size_or_color_unobserved'
    return parse_pack(title)


def main():
    db=connect()
    db.execute('CREATE VIEW v AS SELECT * FROM read_parquet('+lit(LINES/'amazon/verified.parquet')+')')
    listings=db.execute('SELECT product,title,product_group,count(*) n FROM v GROUP BY 1,2,3 ORDER BY 1,2,3').fetchall()
    by_asin=defaultdict(list)
    candidates=[]
    for asin,title,category,n in listings:
        units,key,status=parse_pack(title or '')
        row=dict(product=asin,title=title,category=category,units_per_listing=units,
                 normalized_identity=key,parse_status=status,purchases=n)
        by_asin[asin].append(row)
    families=defaultdict(list)
    for asin,variants in by_asin.items():
        identities={(x['units_per_listing'],x['normalized_identity'],x['category']) for x in variants}
        if len(identities)!=1 or None in next(iter(identities))[:2]:
            continue
        row=variants[0].copy()
        row['purchases']=sum(x['purchases'] for x in variants)
        families[(row['category'],row['normalized_identity'])].append(row)
    for (category,identity),members in families.items():
        if len(members)<2 or len({x['units_per_listing'] for x in members})<2:
            continue
        family_id=hashlib.sha256(json.dumps([category,identity]).encode()).hexdigest()[:24]
        for row in members:
            candidates.append(dict(family_id=family_id,**row))
    write_csv(OUT/'amazon_pack_families.csv',candidates,
        ['family_id','product','title','category','units_per_listing','normalized_identity','parse_status','purchases'])
    groups=defaultdict(list)
    for r in candidates: groups[r['family_id']].append(r)
    selected=random.Random(20261208).sample(sorted(groups),min(200,len(groups)))
    audit=[]
    for i,family_id in enumerate(selected,1):
        audit.append(dict(sample_index=i,family_id=family_id,
            variants=json.dumps([dict(asin=r['product'],units=r['units_per_listing'],title=r['title']) for r in groups[family_id]],ensure_ascii=False),
            same_product='UNREVIEWED',units_correct='UNREVIEWED',correct_units='',reviewer='',reason=''))
    # Never overwrite completed independent judgements on a rerun.
    audit_path=OUT/'amazon_pack_audit.csv'
    if audit_path.exists():
        previous=read_csv(audit_path)
        if [(r['family_id'],r['variants']) for r in previous]!=[(r['family_id'],r['variants']) for r in audit]:
            write_csv(OUT/'amazon_pack_audit_new_draw_REVIEW_REQUIRED.csv',audit)
            raise RuntimeError('Pack draw changed; previous title judgements cannot be carried forward.')
    else:
        write_csv(audit_path,audit,['sample_index','family_id','variants','same_product','units_correct','correct_units','reviewer','reason'])
    db.execute('CREATE TEMP TABLE families(product VARCHAR,family_id VARCHAR,units DOUBLE)')
    if candidates:
        db.executemany('INSERT INTO families VALUES (?,?,?)',[(r['product'],r['family_id'],r['units_per_listing']) for r in candidates])
    coverage=db.execute('SELECT count(*),count(DISTINCT buyer),count(*) FILTER(WHERE f.product IS NOT NULL),'
        'count(DISTINCT buyer) FILTER(WHERE f.product IS NOT NULL) FROM v LEFT JOIN families f USING(product)').fetchone()
    write_csv(OUT/'amazon_pack_coverage.csv',[dict(purchase_lines=coverage[0],households=coverage[1],
        matched_lines=coverage[2],matched_households=coverage[3],matched_line_share=coverage[2]/coverage[0],
        matched_household_share=coverage[3]/coverage[1],candidate_families=len(groups),sampled_families=len(selected),
        seed=20261208,status='TITLE CANDIDATES; REVIEW REQUIRED')])
    log(f'pack candidates: {len(groups)} families; {len(selected)} sampled')
    db.close()


if __name__=='__main__': main()

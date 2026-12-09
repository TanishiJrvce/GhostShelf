"""Law-blind multiscale discontinuity search; legal values enter only comparison()."""
import math


def scan_amounts(amounts, widths=(.02,.04,.08)):
    positive=[float(x) for x in amounts if x is not None and math.isfinite(x) and x>0]
    output=[]
    if not positive:
        return output
    for width in widths:
        bins={}
        for amount in positive:
            index=math.floor(math.log(amount)/width)
            bins[index]=bins.get(index,0)+1
        # Empty cells inside observed support are retained: a hole is information.
        lo,hi=min(bins),max(bins)
        for index in range(lo+2,hi+3):
            a,b,c,d=[bins.get(index+j,0) for j in (-2,-1,0,1)]
            left=(a+b)/2;right=(c+d)/2
            edge=(left-right)/math.sqrt((a+b+c+d)/4+1)
            middle=bins.get(index,0)
            surrounding=(bins.get(index-1,0)+bins.get(index+1,0))/2
            pile=(middle-surrounding)/math.sqrt(middle+surrounding/2+1)
            # A score threshold is only a display/search convention, never a p-value.
            if abs(edge)>=3 or pile>=3:
                output.append(dict(amount=math.exp(index*width),log_bin_width=width,
                    left_count=a+b,right_count=c+d,edge_score=edge,pile_score=pile,
                    score=max(abs(edge),pile),kind='downward_edge' if edge>=3 else
                    'upward_edge' if edge<=-3 else 'local_pile',orders=len(positive)))
    return output


def build(db):
    from phase2_data import records
    groups=records(db,"""SELECT channel,CASE WHEN date<DATE '2025-09-01' THEN 'before_2025_09_01'
        ELSE 'from_2025_09_01' END AS period,list(amount) AS amounts FROM orders
        WHERE market='austin' GROUP BY 1,2""")
    found=[]
    for group in groups:
        for row in scan_amounts(group['amounts']):
            row.update(channel=group['channel'],period=group['period']);found.append(row)
    db.execute('CREATE OR REPLACE TABLE detected_breaks(channel VARCHAR,period VARCHAR,amount DOUBLE,log_bin_width DOUBLE,'
        'left_count BIGINT,right_count BIGINT,edge_score DOUBLE,pile_score DOUBLE,score DOUBLE,kind VARCHAR,orders BIGINT)')
    if found:
        columns=[r[0] for r in db.execute('DESCRIBE detected_breaks').fetchall()]
        db.executemany('INSERT INTO detected_breaks VALUES ('+','.join('?' for _ in columns)+')',
            [[r[c] for c in columns] for r in found])
    # The discovery stage above has no legal thresholds as input.
    db.execute("""CREATE OR REPLACE TABLE threshold_comparison AS WITH law AS (
        SELECT * FROM (VALUES (3000,'City quote band; historical start UNCONFIRMED'),
        (5000,'City department level; historical start UNCONFIRMED'),
        (50000,'MBE/WBE scope differs from competition; historical dates UNCONFIRMED'),
        (78000,'City competitive level; historical chronology UNCONFIRMED'),
        (100000,'State from 2025-09-01; City implementation date UNCONFIRMED'),
        (4000,'PLACEBO'),(10000,'PLACEBO')) AS t(threshold,legal_scope)),
        periods AS (SELECT DISTINCT channel,CASE WHEN date<DATE '2025-09-01' THEN 'before_2025_09_01'
             ELSE 'from_2025_09_01' END AS period FROM orders WHERE market='austin')
        SELECT p.channel,p.period,l.*,d.amount AS nearest_detected_amount,d.kind,d.score,d.log_bin_width,
            abs(d.amount/l.threshold-1) AS relative_distance,
            abs(d.amount/l.threshold-1)<=exp(d.log_bin_width)-1 AS within_one_search_bin
        FROM periods p CROSS JOIN law l LEFT JOIN LATERAL (SELECT * FROM detected_breaks b
            WHERE b.channel IS NOT DISTINCT FROM p.channel AND b.period=p.period
            ORDER BY abs(ln(b.amount/l.threshold)),b.score DESC LIMIT 1) d ON true""")
    return found

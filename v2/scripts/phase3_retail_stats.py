"""Bootstrap matched exact-quantity differences using independent menu measurements."""
from pathlib import Path
import numpy as np
from phase3_events import read_rows
from phase3_stats import interval,divide


def paired_draws(rows,weights):
    matrix=np.zeros((weights.shape[1],4))
    for row in rows:
        matrix[int(row['b'])]+=[float(row['difference']),float(row['active_probability']),float(row['inactive_probability']),1.]
    sums=weights@matrix
    return dict(difference=divide(sums[:,0],sums[:,3]),active_probability=divide(sums[:,1],sums[:,3]),
        inactive_probability=divide(sums[:,2],sums[:,3]))


def estimate(folder,weights):
    folder=Path(folder);rows=read_rows(folder/'contrasts.csv')
    actual=read_rows(folder/'actual_pairs.csv');placebo_pairs=read_rows(folder/'placebo_pairs.csv')
    estimates=[];tests=[]
    for placebo in (False,True):
        pairs=placebo_pairs if placebo else actual
        for kind in ('all_units','incremental'):
            for bandwidth in (.3,.5,.7):
                selected=[r for r in rows if (r['placebo']=='true')==placebo and r['model']==kind and abs(float(r['bandwidth'])-bandwidth)<1e-9]
                draws=paired_draws(selected,weights)
                eligible_pairs=[r for r in pairs if r['model']==kind and abs(float(r['bandwidth'])-bandwidth)<1e-9]
                status='ESTIMATED_ON_RECURRING_HELDOUT_BUYERS' if selected else 'NO_RECURRING_HELDOUT_BUYERS' if eligible_pairs else 'NO_IDENTIFIABLE_MENU_TRANSITIONS'
                for metric,values in draws.items():
                    estimates.append(dict(design='shifted_future_menu_preperiod' if placebo else 'actual_break_transition',
                        model=kind,bandwidth=bandwidth,primary=bandwidth==.5,metric=metric,status=status,
                        eligible_pairs=len(eligible_pairs),evaluated_pairs=len({r['pair_id'] for r in selected}),
                        buyers=len({r['b'] for r in selected}),buyer_pair_comparisons=len(selected),
                        interpretation='Exact-quantity probability difference; conditional on learned menus and recurring purchasers.',**interval(values)))
                if placebo and bandwidth==.5:
                    tests.append(('retail_shuffled_preperiod_'+kind,draws['difference']))
    price=read_rows(folder/'price_validation_by_buyer.csv');totals=np.zeros((weights.shape[1],5))
    for r in price:totals[int(r['b']),:4]=[float(r[k]) for k in ('lines','in_support','explained','explained_in_support')]
    for r in read_rows(folder/'source_counts_by_buyer.csv'):totals[int(r['b']),4]=float(r['lines'])
    sums=weights@totals
    prediction=[]
    for metric,values in [('resolved_menu_coverage',divide(sums[:,0],sums[:,4])),
        ('heldout_price_explanation',divide(sums[:,2],sums[:,0])),
        ('heldout_price_explanation_in_training_support',divide(sums[:,3],sums[:,1]))]:
        prediction.append(dict(metric=metric,scope='Registered retail buyers; prices evaluated without selecting on validation fit.',**interval(values)))
    return estimates,tests,prediction

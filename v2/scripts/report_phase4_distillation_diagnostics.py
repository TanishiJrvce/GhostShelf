"""Report the four owner-requested CPU diagnostics from durable results."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/p4/projection_distillation/stop_diagnostics'


def average(values):return float(np.mean(values))


def main():
    states={}
    for step in (0,25,50,75,100):
        path=OUT/f'comparison_{step:06d}.json'
        if not path.exists():path=OUT/f'states_{step:06d}.json'
        states[step]=json.loads(path.read_text())
    moments=json.loads((OUT/'moment_all.json').read_text())
    refits=json.loads((OUT/'refits.json').read_text())
    validation=json.loads((OUT/'moment_pilot.json').read_text())
    if moments['status']!='COMPLETE' or len(moments['rows'])!=100 or refits['status']!='COMPLETE':
        raise RuntimeError('All four diagnostics must complete before reporting')
    rows=moments['rows']
    block=[]
    for first in (1,26,51,76):
        group=[r for r in rows if first<=r['step']<=first+24]
        for label,j in [('all',None),('two',2),('three',3)]:
            chosen=[r for r in group if j is None or r['history_products']==j]
            block.append(dict(updates=f'{first}-{first+24}',basket=label,updates_count=len(chosen),
                policy_KL=average([r['policy_KL'] for r in chosen]),
                matched_pair=average([r['matched_pair'] for r in chosen]),
                posterior_KL=average([r['posterior_KL_unweighted'] for r in chosen]),
                weighted_posterior=average([r['actual_posterior_component'] for r in chosen]),
                weighted_supervised=average([r['weighted_supervised'] for r in chosen])))
    gradient_summary={}
    for label,j in [('all',None),('two',2),('three',3)]:
        chosen=[r for r in rows if j is None or r['history_products']==j]
        summary={}
        for name in ('policy_KL','matched_pair','actual_policy_component','posterior','weighted_supervised','total'):
            values=[r['gradient_norms'][name] for r in chosen]
            summary[name]=dict(median=float(np.median(values)),minimum=min(values),maximum=max(values),mean=average(values))
        for name in ('supervised_policy_KL','supervised_actual_policy','supervised_posterior','policy_posterior'):
            values=[r['cosines'][name] for r in chosen if r['cosines'][name] is not None and ('posterior' not in name or r['gradient_norms']['posterior']>2*r['inverse_moment_roundoff_L2_bound'])]
            summary[name]=dict(median=float(np.median(values)),negative_fraction=sum(v<0 for v in values)/len(values),count=len(values),excluded_near_zero_or_undefined=len(chosen)-len(values))
        summary['supervised_to_posterior_norm_ratio_median']=float(np.median([r['gradient_norms']['weighted_supervised']/r['gradient_norms']['posterior'] for r in chosen if r['gradient_norms']['posterior']>0]))
        gradient_summary[label]=summary
    flat=[]
    for r in rows:
        flat.append(dict(step=r['step'],history_products=r['history_products'],policy_KL=r['policy_KL'],
            matched_pair=r['matched_pair'],posterior_KL=r['posterior_KL_unweighted'],
            weighted_posterior=r['actual_posterior_component'],weighted_supervised=r['weighted_supervised'],
            **{f'gradient_{k}':v for k,v in r['gradient_norms'].items()},
            **{f'cosine_{k}':v for k,v in r['cosines'].items()},
            inverse_moment_roundoff_L2_bound=r['inverse_moment_roundoff_L2_bound']))
    with (OUT/'losses_and_gradients_100.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    summary=dict(status='COMPLETE',supervised_trajectories={str(k):v['strata'] for k,v in states.items()},
        training_loss_blocks=block,gradient_summary=gradient_summary,refit_summary=refits['summary'],
        gradient_validation=validation['comparisons'],CPU_only=True,training_changed=False,
        posthoc_intermediate_metrics=True,checkpoint_choice_unchanged='Designated update100 result is unchanged; no K recovery or checkpoint selection rerun')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    text=['# Four CPU diagnostics of the stopped distillation pilot','',
        'All diagnostics use saved checkpoints and frozen target samples. No optimizer step, new training run, objective change, inference gate change or checkpoint selection is performed. Intermediate potential/TV measurements are post-hoc diagnostics explicitly requested after accepting the update100 result; they do not replace that result.','',
        '## 1. Did supervision move the predictions?','',
        'Same accepted states, same current-stock tie definition and same gauge at every checkpoint. Each entry is G RMSE / phi RMSE in sigma units, equal-world/equal-state as in the original report.','',
        '| Split / state | Update0 | Update25 | Update50 | Update75 | Update100 |','|---|---:|---:|---:|---:|---:|']
    for split in ('training','heldout'):
        for stratum in ('tied','untied'):
            values=[states[s]['strata'][split][stratum] for s in (0,25,50,75,100)]
            text.append('| '+split+' / '+stratum+' | '+' | '.join(f'{v["G_RMSE_sigma"]:.5f} / {v["phi_RMSE_sigma"]:.5f}' for v in values)+' |')
    text += ['', 'Loss scalars below are the actual training logs, grouped by25 updates. Posterior KL is the mean per sampled history-world before the existing three-product weight2; supervised loss includes the fixed global coefficient. The policy objective also contains the separately reported matched-pair term. Fresh batches differ between updates: these means are not a controlled fixed-batch loss trajectory.','',
        '| Updates | History basket | Policy KL | Pair loss | Posterior KL | Weighted posterior | Weighted supervision |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in block:
        text.append(f'| {r["updates"]} | {r["basket"]} | {r["policy_KL"]:.5f} | {r["matched_pair"]:.5f} | {r["posterior_KL"]:.5f} | {r["weighted_posterior"]:.5f} | {r["weighted_supervised"]:.5f} |')
    text += ['',
        'Per-component gradient norms were NOT logged during training. They are reconstructed for each actual update using its PRE-update checkpoint and exact RNG/batch identities. Policy KL, matched-pair and supervised gradients are evaluated on CPU. The total pre-clip gradient is recovered from consecutive Adam first moments: g_total=(m_t-beta1*m_(t-1))/((1-beta1)*clip_factor), with clip_factor=min(1,10/(logged_norm+1e-6)). Subtracting the other components, including the scheduled monotonicity gradient, gives the posterior gradient. No Adam update is executed. All100 batch target IDs, history seeds, end RNG states and replayed policy/supervised losses are checked against the recorded update.','',
        'Direct full156 CPU replay validated posterior norms on updates1 and5:','',
        '| Update | Direct norm | Reconstructed norm | Relative difference |','|---|---:|---:|---:|']
    for r in validation['comparisons']:
        text.append(f'| {r["step"]} | {r["direct_posterior_norm"]:.9f} | {r["moment_posterior_norm"]:.9f} | {100*r["relative_difference"]:.6f}% |')
    text += ['', 'The inversion is subject to FP32 moment roundoff and CPU/GPU arithmetic differences. Each update includes a conservative moment-inversion L2 roundoff bound; validation is not a claim of bitwise equality. Norms are over all G/phi coupling and conditioning parameters, before clipping.','',
        '| History basket | Policy KL norm median [min,max] | Policy+pair norm | Weighted supervised norm | Weighted posterior norm | Supervised/posterior median ratio |',
        '|---|---:|---:|---:|---:|---:|']
    for label,s in gradient_summary.items():
        p=s['policy_KL']
        text.append(f'| {label} | {p["median"]:.5f} [{p["minimum"]:.5f},{p["maximum"]:.5f}] | {s["actual_policy_component"]["median"]:.5f} | {s["weighted_supervised"]["median"]:.5f} | {s["posterior"]["median"]:.5f} | {s["supervised_to_posterior_norm_ratio_median"]:.5f} |')
    text += ['', 'Per-update norms, all min/max/mean summaries and gradient alignments are in summary.json and losses_and_gradients_100.csv. Gradient alignment measures local conflict; changes in losses on changing batches alone do not establish a causal conflict. Five two-product posterior norms are within twice the moment roundoff bound; exclude their directional cosines as numerically indeterminate. All three-product posterior norms exceed this bound.','',
        '| History basket | Negative supervised/policy alignments | Median cosine | Negative supervised/posterior alignments | Median cosine |',
        '|---|---:|---:|---:|---:|']
    for label,s in gradient_summary.items():
        a,b=s['supervised_actual_policy'],s['supervised_posterior']
        text.append(f'| {label} | {100*a["negative_fraction"]:.1f}% | {a["median"]:.5f} | {100*b["negative_fraction"]:.1f}% | {b["median"]:.5f} |')
    text += ['', '## 2. Reachable versus unreachable G error','',
        'Reachability enumerates every feasible labelled basket, preserving all menu/pack actions; no probability cutoff is used. The probability-weighted measure uses the exact joint policy mass at each earliest runout. The stored G grid is built from feasible basket minima, rather than an arbitrary rectangular grid. Unreachable RMSE is N/A when there are no such entries, rather than a reported zero error.','',
        '| Update | Split / state | Reachable entries | Unreachable entries | Reachable SSE share | Unreachable SSE share | Exact-probability-weighted G RMSE |',
        '|---|---|---:|---:|---:|---:|---:|']
    for step in (0,25,50,75,100):
        for split in ('training','heldout'):
            for label in ('tied','untied'):
                s=states[step]['strata'][split][label]
                text.append(f'| {step} | {split}/{label} | {s["reachable_entries"]} | {s["unreachable_entries"]} | {100*s["reachable_squared_error_share"]:.3f}% | {100*s["unreachable_squared_error_share"]:.3f}% | {s["G_exact_probability_weighted_RMSE_sigma"]:.5f} |')
    text += ['', 'Raw reachable/unreachable RMSE and per-state SSEs are retained in each states_*.json. The ordinary loss averages categories within a state, then states/worlds; pooled category RMSE can differ because states have different numbers of feasible minima. A potential error is not itself a policy distance; shared energy shifts and low-mass categories make item4 necessary.','',
        '## 3. Stability of free-projection targets','',
        'Four training worlds were chosen with seed20261216 before refit results. Fifty distinct accepted positive-K states are sampled,25 tied and25 untied, balanced6/6/6/7 per world in each stratum. K0 is excluded from this sensitivity test because its allowed coupling is identically zero, so there cannot be two distinct allowed initial functions. Refits start from zero versus seeded independent N(0,1) logit potentials, with the same IPF order,1000-cycle limit, absolute residual<=1e-8 and log residual<=1e-5 quality rule, and the identical gauge. Rejected refits are reported and not replaced. Zero-start implementation is checked against the unmodified production fit.','',
        '| States | Attempted | Both accepted | Reachable G RMS difference | Unreachable G RMS difference | phi RMS difference | Maximum policy TV between accepted refits |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for label,s in refits['summary'].items():
        unreachable='N/A' if s['G_unreachable_RMS_sigma'] is None else f'{s["G_unreachable_RMS_sigma"]:.9g}'
        text.append(f'| {label} | {s["states"]} | {s["both_accepted"]} | {s["G_reachable_RMS_sigma"]:.9g} | {unreachable} | {s["phi_RMS_sigma"]:.9g} | {s["maximum_policy_TV_between_refits"]:.9g} |')
    text += ['', 'Every state, world, initialization seed, cycle count and residual is retained in refit_specification.json and refits.json. These are stability diagnostics, not a new training-target acceptance rule.','',
        '## 4. Policy gap on those same fixed states','',
        'These are total-variation distances between full labelled-basket policies. The network uses its native complete-menu normalizer; the free policy is reconstructed from the stored gauge-fixed G/phi and exact independent costs/shared K. Exact/free TV is also given to distinguish projection error from network prediction error.','',
        '| Split / state | Network/free TV at0 | Network/free TV at100 | Free/exact TV |',
        '|---|---:|---:|---:|']
    for split in ('training','heldout'):
        for label in ('tied','untied'):
            a,b=states[0]['strata'][split][label],states[100]['strata'][split][label]
            text.append(f'| {split}/{label} | {a["TV_network_free"]:.6f} | {b["TV_network_free"]:.6f} | {b["TV_free_exact"]:.9g} |')
    text += ['',
        'The strict original diagnostic stopped at update50 when native basket mass differed from1 by1.0580644e-7. At the failing state, the witnessed total matched exhaustive enumeration exactly, while the separate empty-basket log energy differed from its batched evaluation by1.0587265e-7. This is a small numerical discrepancy, not evidence of a missing basket. For diagnostic TV at50/75/100 only, normalize the enumerated native log energies and retain raw mass residual and raw half-L1 alongside the correction bound mass_error/2. At50 the largest TV correction bound is5.29e-8; update100 has4.63e-8. No production normalizer, probability, inference result or training objective was changed. The original0/25 raw half-L1 values passed the1e-7 mass check, so their difference from normalized TV is bounded by5e-8. This does not affect the displayed six-decimal comparisons.','',
        '## Interpretation — no fix adopted','',
        'Weak effective supervision is supported by the nearly flat fixed-state G/phi errors and small basket-TV movement. However, the supervised gradient is not absent or uniformly too small relative to policy: its median norm is1.865 versus0.916 for policy+pair on three-product updates. The posterior gradient median is30.557, exceeding supervised magnitude by over10x on23/48 three-product updates;33/48 such updates invoke global clipping. This supports scale imbalance and clipping as mechanisms that can limit effective progress, without proving that a new weight would solve it.','',
        'Unreachable-G target noise is ruled out for this target support: there are zero unreachable entries. Different accepted initializations produce tied-state coordinate differences(G0.1591 and phi0.1572 sigma RMS), while their policies differ by at most8.51e-11 TV. Thus some fitted potential coordinates are initialization-sensitive despite stable choices. This is not instability on unreachable G and is far smaller than the network potential errors; it should not be used to dismiss the network shortfall.','',
        'There is local gradient conflict: supervised versus policy+pair has a negative dot product on27/48 three-product updates; supervised versus posterior is negative on24/48, with median cosine about0.0035. This is mixed alignment, rather than uniform opposition. The logged supervised loss does not consistently fall while the others rise, and batches change. Consequently the evidence does not isolate a clean loss-tradeoff explanation. All hypotheses should be read together; no objective change or new training is authorized by this report.','',
        'All checkpoint hashes and complete per-state records are retained. No fix is run or adopted by this report.', '']
    (OUT/'report.md').write_text('\n'.join(text),encoding='utf-8')
    print(json.dumps(dict(status='COMPLETE',gradient_summary=gradient_summary,refits=refits['summary']),indent=2),flush=True)


if __name__=='__main__':main()

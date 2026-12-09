"""Retrospective CPU-only comparison AFTER proposal_locked.json was written.

Uses stored checkpoint diagnostics and exact cached likelihoods. Does not load
neural weights, train, select or calibrate final worlds. Missing metrics stay NA.
"""
import hashlib,json,time
import numpy as np
import torch
import phase4_runtime as rt
from train_phase4_extended_runout import cohort
from derive_phase4_acceptance import posterior
from scipy.stats import t
OUT=rt.OUT/'acceptance_derivation'

def score(rows,role):
    result=[]
    for j in (2,3):
        r=[x for x in rows if x['products']==j];W=len(r)
        if not r:continue
        variances=[]
        for x in r:
            g=cohort(x['seed'],j,x['histories'],'cpu',role)
            _,_,_,sd=posterior(g);variances.append((sd**2).mean(0)[1])
        S=float(np.sqrt(np.mean(variances)));bias=float(np.mean([x['signed_neural_minus_exact'][1] for x in r]))
        E=float(np.mean([x['exact_mse'][1] for x in r]));N=float(np.mean([x['neural_mse'][1] for x in r]));R=(N-E)/E if E>0 else None
        D=float(np.mean([x['rms_displacement'][1]**2 for x in r]));V=max(D-bias*bias,0)
        c=np.array([x['neural_coverage90'][1] for x in r]);coverage=float(c.mean());se=float(c.std(ddof=1)/np.sqrt(W));critical=float(t.ppf(.95,W-1))
        screen=.9-critical*se;adequacy=.85+critical*se
        if bool((c==1).all()):lower=float(.05**(1/W));method='Worst-case perfect-cluster all-success exact lower bound'
        elif se==0:lower=max(0,coverage-float(np.sqrt(np.log(20)/(2*W))));method='Bounded Hoeffding lower bound; constant cluster rates'
        else:lower=max(0,coverage-critical*se);method='Approximate Student world-cluster lower bound'
        norm=abs(bias)/S if S>0 else None
        tail=[abs(x['signed_neural_minus_exact'][1])/np.sqrt(v) if v>0 else None for x,v in zip(r,variances)]
        result.append(dict(products=j,worlds=W,histories_per_world=sorted(set(x['histories'] for x in r)),K_exact_posterior_rms_SD=S,
            mean_signed_K_displacement=bias,max_absolute_world_bias=max(abs(x['signed_neural_minus_exact'][1]) for x in r),
            standardized_mean_bias=norm,max_standardized_world_bias=max(v for v in tail if v is not None),
            exact_MSE=E,neural_MSE=N,added_MSE=R,effective_fraction_analogy=1/(1+R) if R is not None and R>-1 else None,
            paired_displacement_MSE=D,paired_centered_variance_over_exact_posterior_variance=V/S**2 if S>0 else None,
            finite_benchmark_cross_term=N-E-D,coverage90=coverage,cluster_MCSE=se,t_critical=critical,
            coverage_screen_threshold=screen,coverage_adequacy_observed_cutoff=adequacy,coverage_lower95=lower,lower_bound_method=method,
            old_K_point_gate=bool(R is not None and R<=.1 and coverage>=.85),
            proposed_point_bias_gate=bool(norm is not None and norm<=.06267596404285296),
            draft_CDF_precision_gate=bool(R is not None and R<=.2297620075931205),
            proposed_precision_gate=bool(R is not None and R<=.10886976781416746),
            proposed_world_bias_gate=all(v is not None and v<=.12541355588642766 for v in tail),
            proposed_coverage_screen=bool(coverage>=screen),proposed_coverage_adequacy=bool(lower>=.85),
            posterior_TV_lower_bound_from_world_bias=max(abs(x['signed_neural_minus_exact'][1]) for x in r)/4,
            posterior_TV_tail_gate=('FAIL_PROVEN_BY_BOUNDED_MEAN' if max(abs(x['signed_neural_minus_exact'][1]) for x in r)/4>.05 else 'NOT_ASSESSABLE_FROM_STORED_AGGREGATES'),economic_pushforward_gate='NOT_ASSESSED_FOR_THIS_CHECKPOINT',
            scope='Point estimates, conditional K/consumption grid. Not a full new-gate pass.'))
    return result

def main():
    torch.set_num_threads(1);p=OUT/'proposal_locked.json';protocol=json.loads(p.read_text());assert protocol['written_before_checkpoint_comparison']
    comparisons=[]
    for step in (0,200):
        path=rt.OUT/f'extended_runout_history/selection/step_{step:06d}.json';d=json.loads(path.read_text())
        comparisons.append(dict(name=f'original_selection_{step}',source=str(path.relative_to(rt.ROOT)),metrics=score(d['worlds'],'selection')))
    path=max((rt.OUT/'posterior_kl_history/probes').glob('step_*.json'));d=json.loads(path.read_text())
    for mode in ('original156','heldout156'):
        rows=[r['recovery'] for r in d['worlds'] if r['cohort']==mode]
        if rows:comparisons.append(dict(name=f'latest_probe_{d["step"]}_{mode}',source=str(path.relative_to(rt.ROOT)),metrics=score(rows,'selection' if mode=='heldout156' else 'training_history')))
    rt.dump(OUT/'checkpoint_comparison.json',dict(status='RETROSPECTIVE_PROPOSAL_ONLY',protocol_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),comparisons=comparisons,
        latest_available_probe_step=d['step'],thresholds_unchanged_after_results=False,eta_and_allocation_unchanged_after_results=True,analytic_correction_after_comparison=True,no_adoption=True))
    print(json.dumps(comparisons),flush=True)

if __name__=='__main__':main()

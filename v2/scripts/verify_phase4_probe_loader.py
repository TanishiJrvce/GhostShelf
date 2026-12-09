"""Memory-only loader change: full seed/order/count check and fixed CPU metrics.

Uses the immutable saved CPU baseline, not a newly overwritten GPU baseline.
No sampling, optimizer steps, history shortening, or model changes occur.
"""
import hashlib,json,time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_posterior_probes import probe_groups
from phase4_posterior_supervision import history_posterior_loss
from phase4_runout_product import RunoutProductPolicy
from run_phase4_sigma_test import peak_memory_mb

OUT=rt.OUT/'posterior_kl_history'

@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');start=time.perf_counter()
    baseline_path=OUT/'probes/step_000200.json';baseline=json.loads(baseline_path.read_text())
    old=[r for r in baseline['worlds'] if r['cohort']!='heldout156']
    expected=[(r['products'],r['cohort'],r['seed'],r['histories']) for r in old]
    state=torch.load(rt.OUT/'extended_runout_history/checkpoints/resume_step_000200.pt',weights_only=True,map_location='cpu')
    actor=RunoutProductPolicy(state['width']);actor.load_state_dict(state['state_dict'])
    observed=[];checks=[];done=set();heldout=[]
    for j,mode,g in probe_groups():
        key=(j,mode,g['seed'],g['histories'])
        if mode=='heldout156':heldout.append(key);continue
        observed.append(key)
        if (j,mode) in done:continue
        before=next(r for r in old if (r['products'],r['cohort'],r['seed'])==(j,mode,g['seed']))
        _,after=history_posterior_loss(actor,g,'cpu',chunk=32,metrics=True)
        errors={k:abs(after[k]-before[k]) for k in ('history_loss','posterior_kl')}
        for k in ('rms_displacement','signed_neural_minus_exact','neural_coverage90','exact_mse','neural_mse','neural_interval_width'):
            errors[k]=float(np.max(np.abs(np.asarray(after['recovery'][k])-np.asarray(before['recovery'][k]))))
        if max(errors.values())>1e-12:raise RuntimeError('Probe metric changed: '+str(errors))
        checks.append(dict(products=j,cohort=mode,seed=g['seed'],histories=g['histories'],absolute_errors=errors));done.add((j,mode))
    if observed!=expected:raise RuntimeError('Fixed probe seeds/order/history counts changed.')
    if len(heldout)!=8:raise RuntimeError('Heldout early probe must contain8 worlds.')
    result=dict(status='PASS',same_seeds_order_history_counts=True,previous_fixed_worlds=observed,heldout_added=heldout,
        compared_worlds=checks,max_absolute_metric_error=max(max(r['absolute_errors'].values()) for r in checks),
        baseline_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        loader_sha256=hashlib.sha256((rt.ROOT/'scripts/phase4_posterior_probes.py').read_bytes()).hexdigest(),
        seconds=time.perf_counter()-start,peak_cpu_mb=peak_memory_mb(),scope='All32 old world identities/order/counts; one world per size/cohort recomputed onCPU;8heldout identities appended separately.')
    rt.dump(OUT/'loader_equivalence.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()

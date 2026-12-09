"""CPU control-flow check: exact reuse, numeric mismatch, identity failure.

Actual four-world numerical equivalence is checked in the GPU preflight.
This fixture substitutes metrics only to verify the fallback cannot be skipped.
"""
import json,tempfile
from copy import deepcopy
from pathlib import Path
import phase4_posterior_probes_second as probes

reference=json.loads((probes.rt.OUT/'posterior_kl_history/probes/step_000200.json').read_text())
rows={r['seed']:r for r in reference['worlds']}
with tempfile.TemporaryDirectory() as folder:
    probes.OUT=Path(folder)
    def cohort(seed,j,histories,*args):return dict(seed=seed,histories=histories)
    probes.cohort=cohort
    mismatch=False;fallback=[]
    def loss(actor,group,*args,**kwargs):
        d=deepcopy({k:v for k,v in rows[group['seed']].items() if k not in ('products','cohort','seed')})
        if mismatch:d['posterior_kl']+=1.
        return None,d
    def full(*args):
        fallback.append(True)
        return dict(seconds=reference['seconds'])
    probes.history_posterior_loss=loss;probes.evaluate=full
    identity=dict(status='PASS',max_log_probability_difference=1e-14)
    probes.rt.dump(probes.OUT/'warm_identity.json',identity)
    result=probes.verified_warm_baseline(None,'cpu')
    assert result['baseline_reuse']['reused'] and not fallback
    assert result['worlds']==reference['worlds'] and result['summary']==reference['summary']
    assert len(result['baseline_reuse']['checks'])==4
    mismatch=True
    probes.verified_warm_baseline(None,'cpu')
    assert len(fallback)==1 and not json.loads((probes.OUT/'baseline_reuse.json').read_text())['reused']
    identity['max_log_probability_difference']=1e-10
    probes.rt.dump(probes.OUT/'warm_identity.json',identity)
    probes.verified_warm_baseline(None,'cpu')
    assert len(fallback)==2
print(json.dumps(dict(status='PASS',checks=['unchanged baseline reuse','metric mismatch full fallback','identity failure full fallback'])))

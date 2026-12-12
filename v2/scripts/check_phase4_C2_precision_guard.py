"""Small CPU boundary check for the exact owner-approved AND/OR semantics."""
import hashlib
import json
from pathlib import Path
from phase4_C2_precision_guard import component_check

limits=dict(posterior_gradient_relative=1e-3,posterior_loss_absolute=1e-4,
            posterior_loss_relative=1e-3)
cases=[
    ('posterior',1e-3,0.,1e-4,True),
    ('posterior',0.,0.,1.00001e-4,False),
    ('posterior',0.,1.,1.0005,True),
    ('posterior',0.,1.,1.002,False),
    ('posterior',1.00001e-3,1.,1.,False),
    ('policy',1.00001e-4,1.,1.,False),
    ('policy',0.,1.,1.00002,False),
    ('matched_pair',0.,1.,1.00002,False),
    ('posterior',0.,0.,0.,True),
    ('posterior',0.,-.1,-.10009,True),
]
rows=[]
for name,g,c,q,expected in cases:
    r=component_check(name,g,c,q,limits)
    if r['passed']!=expected:raise RuntimeError('Owner precision rule boundary mismatch')
    rows.append(dict(component=name,expected=expected,**r))
nonfinite=0
for location in range(3):
    for bad in (float('nan'),float('inf'),float('-inf')):
        args=[0.,1.,1.];args[location]=bad
        try:component_check('posterior',*args,limits)
        except ValueError:nonfinite+=1
        else:raise RuntimeError('Nonfinite precision values must always fail')
root=Path(__file__).resolve().parents[1]
result=dict(status='PASS',CPU_only=True,scalar_cases=rows,nonfinite_cases_stopped=nonfinite,
            neural_queries=0,optimizer_updates=0,GPU_initialized=False,
            source_sha256=hashlib.sha256((root/'scripts/phase4_C2_precision_guard.py').read_bytes()).hexdigest())
dest=root/'results/p4/head4_generalisation_30000/followup_ABC/C2/additions/precision_guard_cpu_check.json'
dest.write_text(json.dumps(result,indent=2,allow_nan=False))
print(json.dumps(dict(status='PASS',scalar_cases=len(rows),nonfinite_cases_stopped=nonfinite,optimizer_updates=0)))

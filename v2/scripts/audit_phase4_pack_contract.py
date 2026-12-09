"""Minimal CPU demonstration of the three-pack interface mismatch."""
import phase4_runtime as runtime
from dataclasses import replace
import numpy as np
from phase4_exact import Item,Scenario,solve
from phase4_scenarios import context,pad_single

item=Item(capacity=3,usage=1,prices=(1.,1.,1.),schedule='pack',packs=((1.,1.),(2.,1.8)))
two=Scenario((item,),price_transition=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)))
three=replace(two,items=(replace(item,packs=(*item.packs,(3.,2.5))),))
same=bool(np.array_equal(context(two),context(three)))
reference=solve(three);error=None
try:pad_single([reference])
except ValueError as exc:error=str(exc)
runtime.dump(runtime.ROOT/'results/audit_p0_p4/three_pack_contract.json',dict(
    two_and_three_pack_neural_contexts_identical=same,
    exact_reference_supports_three_packs=True,reference_actions=len(reference['quantities']),
    surrogate_batch_accepts_three_packs=error is None,batch_exception=error,
    interpretation='An unsupported interface is reproduced. It does not show that real records were silently truncated in a running market fit; no such fit exists.'))
print('Same neural context:',same,'; three-pack batch rejected:',error is not None)

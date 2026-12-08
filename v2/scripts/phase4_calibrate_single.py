"""Select numerical refinement depth on validation settings; test once afterward."""
import json
import time
from pathlib import Path
import phase4_runtime as runtime
import torch
from phase4_single import SingleValue,tensors,surrogate_policy
from phase4_train_single import dataset,accuracy,save_weights,GATE


def calibrate():
    torch.set_num_threads(1)
    saved=torch.load(runtime.OUT/'single_best.pt',weights_only=True,map_location='cpu')
    model=SingleValue(saved['width']);model.load_state_dict(saved['state_dict'])
    # Execute the deepest candidate on CPU before any GPU profiling.
    cpu=tensors({k:v[:3] for k,v in dataset('single_validation',512,9471).items()})
    policy,_,_=surrogate_policy(model,cpu,8)
    if not torch.isfinite(policy).all():raise RuntimeError('Refinement CPU dry run failed.')
    model=model.cuda();validation=tensors(dataset('single_validation',512,9471),'cuda')
    profile=[];chosen=None
    for depth in (0,2,3,4,6,8):
        start=time.perf_counter();score=accuracy(model,validation,depth);torch.cuda.synchronize()
        profile.append(dict(refinements=depth,seconds=time.perf_counter()-start,metrics=score))
        print(json.dumps(dict(refinements=depth,mean_tv=score['mean_tv'],p95=score['percentile95_tv'],passed=score['passed'])),flush=True)
        if chosen is None and score['passed']:chosen=depth
    runtime.dump(runtime.OUT/'single_refinement_calibration.json',dict(selection='Smallest validation-passing numerical depth; unchanged accuracy tolerances.',
        selected_depth=chosen,profile=profile))
    if chosen is None:raise RuntimeError('No validated refinement depth passed; surrogate remains unfrozen.')
    testing=tensors(dataset('single_final_test_v3',512,39471),'cuda')
    score=accuracy(model,testing,chosen);pure=accuracy(model,testing,0)
    result=dict(status='PASS' if score['passed'] else 'FAILED',gate={**GATE,'refinement_steps':chosen},pure_neural=pure,refined=score,
        architecture='EOQ/price-expectation neural warm start with differentiable soft policy-evaluation layers',
        refinement_selection='Validation-only calibration; a new untouched test seed is used after selection.',
        training_settings=4096,validation_settings=512,test_settings=512,real_purchase_rows_used=0,
        peak_gpu_mb=torch.cuda.max_memory_allocated()/1024**2)
    runtime.dump(runtime.OUT/'single_v1.json',result)
    if not score['passed']:raise RuntimeError('Calibrated surrogate failed on untouched test settings.')
    save_weights(runtime.OUT/'single_decoder.pt',model,refinement_steps=chosen,v1_passed=True)
    return result

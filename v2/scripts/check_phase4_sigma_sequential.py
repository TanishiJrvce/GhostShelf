"""CPU checks for checkpoint-compatible canonical shared-cost inputs."""
import time
import torch
import phase4_runtime as rt
from phase4_sigma_sequential import SigmaCommonLinear,SigmaSequentialTripPolicy
from train_phase4_sequential import data,controls
from phase4_sigma_batch import WorkspaceCache


def main():
    start=time.perf_counter();torch.set_num_threads(1)
    x=torch.zeros((2,20));x[:,-8]=torch.tensor([2.,6.]);x[:,-7]=torch.tensor([.1,.3]).log()
    converted=SigmaCommonLinear.canonical_input(x)
    error=float(abs(converted[:,-8]-torch.log1p(torch.tensor(20.))).max())
    if error>1e-6:raise RuntimeError('K/sigma conversion depends on monetary units.')
    saved=torch.load(rt.OUT/'history_training/warm_start/sequential.pt',weights_only=True,map_location='cpu')
    actor=SigmaSequentialTripPolicy(saved['width']);actor.load_state_dict(saved['state_dict'])
    cache=WorkspaceCache(data(),'cpu',256*1024**2);work=[cache.get(j,i) for j in (2,3) for i in range(4)]
    with torch.no_grad():contracts=controls(actor,work)
    result=dict(status='PASS',canonical_input_error=error,contracts=contracts,seconds=time.perf_counter()-start,
        scope='Input units, loading, independence and pack odds only; no accuracy/recovery pass and not used by running v1 pilot.')
    rt.dump(rt.OUT/'history_training/sigma_sequential_cpu.json',result);print(result,flush=True)


if __name__=='__main__':main()

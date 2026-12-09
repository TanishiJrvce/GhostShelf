"""Check cached observed-basket scoring against the archived fitted function."""
import importlib.util,json,time
import phase4_runtime as rt
import torch
from phase4_sequential_actor import SequentialTripPolicy
from train_phase4_sequential import data,batch
from phase4_sigma_batch import WorkspaceCache


def main():
    torch.set_num_threads(1);start=time.perf_counter()
    path=rt.ROOT/'scripts/revisions/sequential_v1/phase4_sequential_actor.py'
    spec=importlib.util.spec_from_file_location('archived_sequential',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    saved=torch.load(rt.OUT/'sequential_conditional/best.pt',weights_only=True,map_location='cpu')
    old=module.SequentialTripPolicy(saved['width']);old.load_state_dict(saved['state_dict'])
    new=SequentialTripPolicy(saved['width']);new.load_state_dict(saved['state_dict'])
    cache=WorkspaceCache(data(),'cpu',256*1024**2);maximum=0.;sampler_error=0.
    with torch.no_grad():
        for j in (2,3):
            for index in range(4):
                m=cache.get(j,index);ids=torch.arange(min(8,len(m['stocks'])));w,s,p=batch(m,ids)
                actions=m['actions'][None].expand(len(ids),-1,-1)
                a=old.log_prob(old.distribution(w,s,p),actions);d=new.distribution(w,s,p);b=new.log_prob(d,actions)
                finite=torch.isfinite(a);maximum=max(maximum,float((a[finite]-b[finite]).abs().max()))
                chosen=b.argmax(-1);observed=actions[torch.arange(len(ids)),chosen]
                observed_old=old.log_prob(old.distribution(w,s,p),observed[:,None])
                observed_new=new.log_prob(d,observed[:,None]);maximum=max(maximum,float((observed_new-observed_old).abs().max()))
                sampled,logs=new.sample(d);scored=new.log_prob(d,sampled[:,None])[:,0]
                sampler_error=max(sampler_error,float((logs-scored).abs().max()))
        invalid=s.clone();invalid[0,0]=-1
        try:new.distribution(w,invalid,p)
        except ValueError:pass
        else:raise RuntimeError('Invalid physical inventory was accepted.')
    if maximum>1e-7 or sampler_error>1e-7:raise RuntimeError('Caching changed the fitted function or sample probabilities.')
    result=dict(status='PASS',archived_logprob_max_difference=maximum,sample_score_max_difference=sampler_error,
        invalid_stock_rejected=True,source_fixed_step=saved['step'],seconds=time.perf_counter()-start)
    rt.dump(rt.OUT/'sequential_actor/cached_scoring_cpu.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()

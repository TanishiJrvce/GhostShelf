"""Paired displacement/width diagnostics for completed history-learning fixtures."""
import argparse,itertools
import numpy as np
import torch
import phase4_runtime as rt
from fit_phase4_history_fixture import fixture,probabilities,RunoutPolicy,SequentialTripPolicy
from phase4_history_objective import filtered_history
from calibrate_phase4_downstream import posterior


@torch.no_grad()
def main():
    import json
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);args=ap.parse_args()
    output=rt.OUT/'history_training'/args.tag;manifest=json.loads((output/'manifest.json').read_text())
    if manifest['status']!='COMPLETE':raise RuntimeError('Wait until both actors finish.')
    torch.set_num_threads(1);f=fixture(manifest['args']['products']);data=f['data']['validation']
    candidates=list(itertools.product(*f['coordinates']));truth=np.array([.5,1.]);result={}
    exact=np.stack([e[156][0].numpy() for e in data['exact']],1)
    ep=posterior(exact,candidates,truth)
    for name,cls in (('runout',RunoutPolicy),('sequential',SequentialTripPolicy)):
        rows=[]
        for label,path in [('before',rt.OUT/'history_training/warm_start'/(name+'.pt')),
                           ('after',output/(name+'_best.pt'))]:
            saved=torch.load(path,weights_only=True,map_location='cpu');actor=cls(saved['width']);actor.load_state_dict(saved['state_dict'])
            scores=[]
            for i,record in enumerate(f['records']):
                q=probabilities(actor,record).exp();score,_=filtered_history(q,data['plans'][i]);scores.append(score.numpy())
            p=posterior(np.stack(scores,1),candidates,truth)
            exact_mse=((ep['mean']-truth)**2).mean(0);neural_mse=((p['mean']-truth)**2).mean(0)
            rows.append(dict(stage=label,exact_mean=ep['mean'].mean(0).tolist(),neural_mean=p['mean'].mean(0).tolist(),
                signed_neural_minus_exact=(p['mean']-ep['mean']).mean(0).tolist(),
                rms_displacement=np.sqrt(((p['mean']-ep['mean'])**2).mean(0)).tolist(),
                exact_mse=exact_mse.tolist(),neural_mse=neural_mse.tolist(),absolute_added_mse=(neural_mse-exact_mse).tolist(),
                exact_coverage=ep['coverage'].mean(0).tolist(),neural_coverage=p['coverage'].mean(0).tolist(),
                exact_interval_width=(ep['high']-ep['low']).mean(0).tolist(),
                neural_interval_width=(p['high']-p['low']).mean(0).tolist()))
        result[name]=rows
    report=dict(status='MEASURED',scope='One small training-world fixture, four independent validation histories; not a recovery gate.',
        parameter_order=['product_1_usage','shared_trip_cost'],truth=truth.tolist(),by_actor=result)
    rt.dump(output/'paired_displacement.json',report);print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()

"""Evaluation-only likelihood curves; never changes supervision or parameters."""
import json,math
import numpy as np
import torch
import phase4_runtime as rt
from train_phase4_extended_runout import cohort
from phase4_observed_history import query_logs
from phase4_logbeliefs import score_with_log_beliefs
from phase4_runout_product import RunoutProductPolicy

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    out=rt.OUT/'runout_history_v2/canary';out.mkdir(parents=True,exist_ok=True)
    g=cohort(1740946,3,8,'cpu','selection')
    saved=torch.load(rt.OUT/'extended_runout_history/checkpoints/resume_step_000200.pt',weights_only=True,map_location='cpu')
    actor=RunoutProductPolicy(saved['width']);actor.load_state_dict(saved['state_dict'])
    exact=torch.stack([r['exact'][156][0] for r in g['records']],-1)
    neural=torch.stack([score_with_log_beliefs(query_logs(actor,r['world'],r['plan'],'cpu',32),r['plan'])[1][156][0] for r in g['records']],-1)
    candidates=len(g['coordinates'][1]);curves=[]
    for index in range(g['histories']):
        e=torch.logsumexp(exact[index].reshape(-1,candidates),0)-math.log(g['grid'][0])
        n=torch.logsumexp(neural[index].reshape(-1,candidates),0)-math.log(g['grid'][0])
        er=e-e.max();nr=n-n.max();mass=torch.softmax(e,0)
        order=torch.sort(e,descending=True).values
        curves.append(dict(history=index,K=g['coordinates'][1],exact_loglikelihood=e.tolist(),neural_loglikelihood=n.tolist(),
            exact_relative=er.tolist(),neural_relative=nr.tolist(),exact_peak_K=g['coordinates'][1][int(e.argmax())],
            neural_peak_K=g['coordinates'][1][int(n.argmax())],exact_max_posterior_mass=float(mass.max()),
            exact_loglikelihood_range=float(e.max()-e.min()),exact_top_two_gap=float(order[0]-order[1])))
    rt.dump(out/'curves.json',dict(scope='Step200 canary; 156 weeks; marginal over consumption under identical uniform candidate prior; conditional on recorded price path',truth=g['truth'],curves=curves))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,2,figsize=(10,12),constrained_layout=True)
    for ax,row in zip(axes.flat,curves):
        ax.plot(row['K'],row['exact_relative'],'o-',label='Exact')
        ax.plot(row['K'],row['neural_relative'],'s--',label='Neural, step 200')
        ax.set(title=f'History {row["history"]+1}',xlabel='K',ylabel='Log likelihood minus own maximum')
        ax.legend();ax.grid(alpha=.25)
    fig.savefig(out/'curves.png',dpi=160);plt.close(fig)
    print(json.dumps([dict(history=x['history'],exact_peak_K=x['exact_peak_K'],max_mass=x['exact_max_posterior_mass'],range=x['exact_loglikelihood_range'],top_two_gap=x['exact_top_two_gap']) for x in curves]),flush=True)

if __name__=='__main__':main()

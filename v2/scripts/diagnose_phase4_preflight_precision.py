"""Frozen16-query arithmetic check. No optimizer step or precision-guard change."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import phase4_head4_full_objective as core
from phase4_information_models import model
from phase4_observed_history import physical_logs
from phase4_basket import take_world
from phase4_background_budget import register
from preflight_phase4_head4_full_objective import PacedGPU,nvidia,SEED
from diagnose_phase4_fresh_recovery15000 import setup


def fp64_copy(actor):
    actor=copy.deepcopy(actor).double()
    for layer in actor.modules():
        if isinstance(layer,nn.Linear):
            layer.register_forward_pre_hook(lambda module,args:(args[0].to(module.weight.dtype),))
    return actor


@torch.no_grad()
def main():
    setup();register('precision_path_diagnostic');out=core.RUN/'followup_ABC/C'
    spec=json.loads((core.DATA/'inventory.json').read_text());index=json.loads((core.RUN/'aligned_training_tv/full_history_index.json').read_text())
    rng=np.random.default_rng(SEED);core.select_batch(spec,rng);group=core.select_histories(index,rng,2)[0];r=group['records'][4];plan=r['plan']
    cpu=model('Bhead4')[0];cpu.load_state_dict(torch.load(core.RUN/'checkpoints/step_015000.pt',map_location='cpu',weights_only=True)['state_dict']);cpu.eval()
    torch.cuda.init();before=nvidia();remaining=5800-before-64
    if remaining<=0:raise RuntimeError('No memory margin for frozen precision check')
    torch.cuda.set_per_process_memory_fraction(remaining*2**20/torch.cuda.get_device_properties(0).total_memory)
    pace=PacedGPU();results={}
    for label,a in [('original_mixed_precision',cpu),('frozen_full_FP64_linear_control',fp64_copy(cpu))]:
        b=copy.deepcopy(a).cuda();equal=all(torch.equal(x.cpu(),y.cpu()) for x,y in zip(a.state_dict().values(),b.state_dict().values()))
        rows=[]
        for first in range(0,min(16,plan['query_count']),4):
            ids=torch.arange(first,min(first+4,16,plan['query_count']));q=plan['query_quantities'][ids]
            wc=take_world(r['world'],torch.zeros(len(ids),dtype=torch.long));wg={k:v.cuda() for k,v in wc.items()}
            c=a.distribution(wc,plan['query_stock'][ids],plan['query_price'][ids]);lc=physical_logs(a,c,q)
            import time
            tick=time.perf_counter();d=b.distribution(wg,plan['query_stock'][ids].cuda(),plan['query_price'][ids].cuda());lg=physical_logs(b,d,q.cuda());pace(tick)
            rows.append(dict(log_observation_max_absolute=float(abs(lc-lg.cpu()).max()),feature_max_absolute=float(abs(c['features']-d['features'].cpu()).max()),
               base_Q_max_absolute=float(abs(c['local']['base_q']-d['local']['base_q'].cpu()).max()),log_normalizer_max_absolute=float(abs(c['logz']-d['logz'].cpu()).max())))
        results[label]=dict(weights_and_buffers_bitwise_equal=equal,queries=sum(min(4,16-i) for i in range(0,16,4)),maxima={key:max(x[key] for x in rows) for key in rows[0]},chunks=rows)
        del b;torch.cuda.empty_cache()
    result=dict(status='FROZEN_DIAGNOSTIC_COMPLETE',world_seed=group['seed'],candidate=4,results=results,
        full_preflight_pass=False,guard_unchanged=True,parameters_updated=False,head4_unchanged=True,
        interpretation='CPU/GPU arithmetic comparison at identical weights and inputs. FP64 control is a frozen diagnostic only, not an adopted model/trainer change. Small16-query check does not establish full-history or full-gradient precision.')
    (out/'frozen_precision_path.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()

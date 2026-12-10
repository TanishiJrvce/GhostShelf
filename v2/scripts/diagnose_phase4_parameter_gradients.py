"""Ten actual three-product batches: gradient flow by parameter group."""
import json
import time
import numpy as np
import torch
import phase4_runtime as rt
import train_phase4_extended_runout as base
from phase4_distillation_mechanics import OUT,PARENT,GROUPS,group_name,load
from phase4_distillation_data import Targets,prepare_pool,supervised_batch
from diagnose_phase4_distillation_gradients import policy_gradients,vector,close
from diagnose_phase4_distillation_moments import invert_moment,history_rng_draw


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');base.OUT=OUT
    logs={r['step']:r for r in (json.loads(s) for s in (PARENT/'pilot_losses.jsonl').read_text().splitlines())}
    available=[s for s in sorted(logs) if logs[s]['history_products']==3]
    steps=[available[int(i)] for i in np.linspace(0,len(available)-1,10).round().astype(int)]
    rt.dump(OUT/'gradient_group_specification.json',dict(steps=steps,selection='Evenly spaced across the48 three-product updates, fixed before group results',
        grouping={'shared_trunk':['menu','item','pool'],'conditioning_inputs':['condition_item','condition_pool','phi_condition'],'G_head':['head'],'phi_head':['phi']},CPU_only=True))
    pool=prepare_pool(base.pool(4,32,'cpu'));targets=Targets();rows=[]
    for step in steps:
        path=OUT/'gradient_groups'/f'{step:03d}.json'
        if path.exists():rows.append(json.loads(path.read_text()));continue
        tick=time.perf_counter();actor,before=load(step-1);_,after=load(step)
        record=logs[step];total,bound,factor=invert_moment(actor,before,after,record)
        rng=np.random.default_rng();rng.bit_generator.state=before['rng_state'];actor.zero_grad()
        metrics,pg=policy_gradients(actor,pool,rng);policy=pg['KL']+pg['pair']
        actor.zero_grad();ids=targets.draw(rng)
        if ids!=[r['rowid'] for r in record['supervised']['rows']]:raise RuntimeError('Supervised sample mismatch')
        weight=before['configuration']['global_supervised_weight']
        supervision=supervised_batch(actor,targets,ids,'cpu',weight=weight);sg=vector(actor)
        if history_rng_draw(rng,3)!=record['history_seeds']:raise RuntimeError('History sample mismatch')
        if step%25==0:raise RuntimeError('Selected update unexpectedly includes monotonicity term')
        if rng.bit_generator.state!=after['rng_state']:raise RuntimeError('Update RNG mismatch')
        posterior=total-policy-sg
        close('policy scalar',metrics['policy_KL'],record['policy']['policy_kl'])
        close('supervised scalar',supervision['unweighted_loss'],record['supervised']['unweighted_loss'])
        saved=json.loads((PARENT/f'stop_diagnostics/moment_gradients/{step:03d}.json').read_text())
        for label,value in [('actual_policy_component',policy),('weighted_supervised',sg),('posterior',posterior)]:
            close('previous reconstruction '+label,float(value.norm()),saved['gradient_norms'][label])
        indices={g:[] for g in GROUPS};offset=0
        for name,p in actor.named_parameters():
            indices[group_name(name)].append(torch.arange(offset,offset+p.numel()));offset+=p.numel()
        groups={}
        for group,parts in indices.items():
            index=torch.cat(parts)
            groups[group]=dict(weighted_supervised=float(sg[index].norm()),unweighted_supervised=float(sg[index].norm())/weight,
                policy_plus_pair=float(policy[index].norm()),posterior=float(posterior[index].norm()),parameters=int(len(index)))
        row=dict(step=step,preupdate_checkpoint=step-1,groups=groups,seconds=time.perf_counter()-tick,
            posterior_gradient_provenance='Consecutive saved Adam first moments minus CPU-replayed actual policy+pair and supervised gradients; same method already validated against direct full-history gradients',
            inverse_moment_roundoff_L2_bound=bound,clip_factor=factor,production_changed=False)
        rt.dump(path,row);rows.append(row);rt.dump(OUT/'gradient_group_progress.json',dict(completed=len(rows),total=10,step=step))
        print(json.dumps(row),flush=True)
    summary={g:{term:dict(median=float(np.median([r['groups'][g][term] for r in rows])),minimum=min(r['groups'][g][term] for r in rows),maximum=max(r['groups'][g][term] for r in rows)) for term in ('weighted_supervised','policy_plus_pair','posterior')} for g in GROUPS}
    rt.dump(OUT/'gradient_groups.json',dict(status='COMPLETE',rows=rows,summary=summary,CPU_only=True,production_changed=False))


if __name__=='__main__':main()

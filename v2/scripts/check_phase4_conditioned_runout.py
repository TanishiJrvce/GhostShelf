"""CPU warm identity, normalizer, K0, pack odds, money scale and gradients."""
import json,torch
import phase4_runtime as rt
from phase4_conditioned_runout import ConditionedRunoutPolicy,single_conditions
from phase4_runout_product import RunoutProductPolicy
from train_phase4_extended_runout import cohort
from phase4_basket import joint_actions
from phase4_menu_economics import local_economics
torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
state=torch.load(rt.OUT/'posterior_kl_history/checkpoints/step_000400.pt',weights_only=True,map_location='cpu')
a=RunoutProductPolicy(state['width']);a.load_state_dict(state['state_dict'])
b=ConditionedRunoutPolicy(state['width']);missing=b.load_state_dict(state['state_dict'],strict=False).missing_keys
if any(not k.startswith(('condition_item.','condition_pool.','phi_condition.')) for k in missing):raise RuntimeError('Unexpected warm key mismatch')
errors=dict(warm_logprob=0.,normalization=0.,K0=0.,pack=0.,money_scale=0.,cycle_equation=0.);pack_pairs=0
for seed in (1550931,1550932,1550933,1550934):
 g=cohort(seed,3,4,'cpu','training_history');w=g['records'][len(g['records'])//2]['world']
 stock=torch.zeros((1,3));price=torch.tensor([seed%3]);actions=joint_actions(w)[None]
 p=a.log_prob(a.distribution(w,stock,price),actions);q=b.log_prob(b.distribution(w,stock,price),actions);valid=torch.isfinite(p)
 if not torch.equal(valid,torch.isfinite(q)):raise RuntimeError('Warm support mismatch')
 errors['warm_logprob']=max(errors['warm_logprob'],float(abs(p[valid]-q[valid]).max().detach()))
 errors['normalization']=max(errors['normalization'],abs(float(q.exp().sum().detach())-1))
 zero=dict(w,shared=torch.zeros_like(w['shared']));d=b.distribution(zero,stock,price);z=b.log_prob(d,actions)
 independent=sum(d['logw'][:,j,actions[0,:,j]] for j in range(3));mask=torch.isfinite(independent)
 errors['K0']=max(errors['K0'],float(abs(z[mask]-independent[mask]).max().detach()))
 scaled={k:(v*2 if k in ('money','cash','shared','sigma') else v) for k,v in w.items()};s=b.log_prob(b.distribution(scaled,stock,price),actions)
 errors['money_scale']=max(errors['money_scale'],float(abs(s[valid]-q[valid]).max().detach()))
 local=local_economics(w,stock,price)
 for j in range(3):
  for x in range(w['quantities'].shape[-1]):
   for y in range(x+1,w['quantities'].shape[-1]):
    if w['quantities'][0,j,x]!=w['quantities'][0,j,y]:continue
    aa=torch.zeros((1,2,3),dtype=torch.long);aa[0,0,j]=x;aa[0,1,j]=y
    logs=b.log_prob(b.distribution(w,stock,price),aa)
    if torch.isfinite(logs).all():
     target=-(local['cost'][0,j,x]-local['cost'][0,j,y])/w['sigma'][0]
     errors['pack']=max(errors['pack'],float(abs(logs[0,0]-logs[0,1]-target).detach()));pack_pairs+=1
 table=single_conditions(w);tr=w['transition'][0].double();tr/=tr.sum(-1,keepdim=True)
 for j in range(3):
  for stock_id in range(int(w['context'][0,j,5]*2)+1):
   destination=max(0,round(stock_id-float(w['context'][0,j,4])*2))
   c=table[0,j,:,stock_id,1];porder=table[0,j,:,stock_id,0]
   residual=c-1-(1-porder)*(tr@table[0,j,:,destination,1]);errors['cycle_equation']=max(errors['cycle_equation'],float(abs(residual).max()))
 b.zero_grad();(-q[valid].mean()).backward()
 if not all(bool(torch.isfinite(v.grad).all()) for v in b.parameters() if v.grad is not None):raise RuntimeError('Nonfinite conditioned gradient')
if errors['warm_logprob']>1e-12 or any(v>1e-8 for k,v in errors.items() if k!='warm_logprob') or pack_pairs==0:raise RuntimeError(json.dumps(dict(errors=errors,pack_pairs=pack_pairs)))
result=dict(status='PASS',errors=errors,pack_pairs=pack_pairs,finite_gradients=True,new_paths_zero_output_at_warm_start=True,cycle_definition='Expected weeks THROUGH next positive independent order; immediate reorder counts1, equation C=1+P(no order)*Pprice*C(next no-order stock)',inputs=['exact reorder probability','log1p(expected cycle weeks)','log1p(current cover)'])
rt.dump(rt.OUT/'projection_distillation/conditioning_cpu.json',result);print(json.dumps(result))

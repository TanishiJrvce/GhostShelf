"""Compare network and oracle potentials in the SAME probability-invariant gauge."""
import torch
from phase4_menu_economics import local_economics
from phase4_single import normalize_context
def supervised_or_zero(actor,world,stock,price,target,accepted):
 """Eligibility masks ONLY this optional loss, never policy/history inputs."""
 if not accepted:
  return next(actor.parameters()).sum()*0.,dict(supervised_applied=False,reason='Rejected projection; policy and posterior losses remain applicable')
 value,detail=loss(actor,world,stock,price,target)
 return value,dict(detail,supervised_applied=True)

def loss(actor,world,stock,price,target):
 if len(stock)!=1:raise ValueError('One ragged projection state per call; average across states outside')
 local=local_economics(world,stock,price);features=actor.features(world,stock,price,local)
 j=stock.shape[1];context=normalize_context(world['context'].reshape(-1,32)).reshape(1,j,32)
 gate=(world['shared'].double()/world['sigma'].double());gate=gate/(1+gate)
 minima=torch.as_tensor(target['minimums'],device=stock.device,dtype=torch.float64)
 g=actor.coupling(features,minima[None],gate)[0];phis=[];shifts=[]
 for item in range(j):
  values=torch.as_tensor(target[f'phi_values{item}'],device=stock.device,dtype=torch.float64)
  cover=torch.zeros((1,j,len(values)),device=stock.device,dtype=torch.float64);cover[0,item]=values[:,1]
  raw=actor.phi_selected(features,context,cover,values[:,0][None],gate)[0,item]
  groups=torch.searchsorted(minima,values[:,0].contiguous());count=torch.zeros_like(minima).scatter_add(0,groups,torch.ones_like(raw))
  if bool((count==0).any()):raise RuntimeError('Missing feasible phi category for a minimum')
  shift=torch.zeros_like(minima).scatter_add(0,groups,raw)/count
  phis.append(raw-shift[groups]);shifts.append(shift)
 g=g+torch.stack(shifts).sum(0);g=g-g[-1]
 gtarget=torch.as_tensor(target['G'],device=stock.device,dtype=torch.float64)
 phi_loss=torch.stack([(value-torch.as_tensor(target[f'phi{i}'],device=stock.device,dtype=torch.float64)).square().mean() for i,value in enumerate(phis)]).mean()
 g_loss=(g-gtarget).square().mean()
 return .5*(g_loss+phi_loss),dict(G_MSE=float(g_loss.detach()),phi_MSE=float(phi_loss.detach()),G_RMSE=float(g_loss.detach().sqrt()),phi_RMSE=float(phi_loss.detach().sqrt()),potential_units='sigma',MSE_units='sigma_squared',gauge='G(max minimum)=0; per-product phi uniform conditional centring')

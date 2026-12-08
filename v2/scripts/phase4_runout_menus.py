"""Complete-menu worlds and joint training physics, without legacy pack limits."""
import phase4_runtime
import torch
from phase4_menu_economics import compile_menu, independent_values, local_economics
from phase4_basket import take_world, joint_actions


@torch.no_grad()
def replace_menus(w,menus):
    j=len(menus);device=w['context'].device
    compiled=[compile_menu(m,float(w['context'][0,k,5]),float(w['context'][0,k,10])) for k,m in enumerate(menus)]
    a=max(len(c['quantities']) for c in compiled);grid=w['base_values'].shape[-1]
    q=torch.zeros((1,j,a),device=device);cash=torch.zeros((1,j,3,a),device=device,dtype=torch.float64)
    valid=torch.zeros((1,j,3,a),device=device,dtype=torch.bool)
    values=torch.zeros((1,j,3,grid),device=device,dtype=torch.float64);trips=torch.zeros_like(values)
    for k,c in enumerate(compiled):
        n=len(c['quantities']);q[0,k,:n]=c['quantities'].to(device);cash[0,k,:,:n]=c['cash'].to(device);valid[0,k,:,:n]=c['action_valid_by_regime'].to(device)
        stock=torch.arange(grid,device=device).float()[None]*.5;sv=stock<=w['context'][0,k,5]+1e-8
        v,t,_=independent_values(w['context'][:,k],q[:,k],cash[:,k]/w['money'][:,k,None,None],valid[:,k],stock,sv)
        values[:,k]=v;trips[:,k]=t
    result={k:v for k,v in w.items() if k not in ('pack_counts','quantities','action_valid','base_values','base_trips')}
    result.update(quantities=q,cash=cash,action_valid_by_regime=valid,action_valid=valid.any(2),base_values=values,base_trips=trips)
    return result,compiled


def prepare_complete(w):
    if len(w['money'])!=1:raise ValueError('One complete-menu world per exact workspace.')
    j=w['money'].shape[1];device=w['money'].device
    grids=[torch.arange(int(c*2)+1,device=device).float()*.5 for c in w['context'][0,:,5]]
    inventory=torch.cartesian_prod(*grids).reshape(-1,j);s=len(inventory);actions=joint_actions(w);a=len(actions)
    estimated=8*((3*s)**2*3+s*3*a*8)
    if estimated>1_200_000_000:raise MemoryError('Exact complete-menu training workspace exceeds the 1.2GB reference budget.')
    stocks=inventory.repeat(3,1);prices=torch.arange(3,device=device).repeat_interleave(s)
    expanded=take_world(w,torch.zeros(3*s,device=device,dtype=torch.long));local=local_economics(expanded,stocks,prices)
    costs=[];afters=[];valid=[]
    for k in range(j):
        ids=actions[:,k][None].expand(3*s,a)
        costs.append(torch.gather(local['cost'][:,k],1,ids));afters.append(torch.gather(local['after'][:,k],1,ids))
        valid.append(torch.gather(local['feasible'][:,k],1,ids))
    cost=sum(costs)+expanded['shared'][:,None]*actions.gt(0).any(-1)[None]
    after=torch.stack(afters,-1);feasible=torch.stack(valid,-1).all(-1)
    coordinate=after[:s]*2
    if float(abs(coordinate-coordinate.round()).max())>1e-7:raise ValueError('Exact reference needs grid-aligned usage/quantities.')
    index=torch.zeros((s,a),device=device,dtype=torch.long);stride=1
    for k in reversed(range(j)):
        index+=coordinate[:,:,k].round().long().clamp(0,len(grids[k])-1)*stride;stride*=len(grids[k])
    return dict(world=w,expanded=expanded,inventory=inventory,stocks=stocks,prices=prices,actions=actions,
        cost=cost.reshape(3,s,a),valid=feasible.reshape(3,s,a),next=index,corners=[index],weights=[torch.ones_like(index,dtype=torch.float64)],s=s,a=a)

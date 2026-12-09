"""Compile full menus into decoder worlds without truncating tiers or packs."""
import phase4_runtime
import torch
from phase4_value_worlds import value_world
from phase4_menu_economics import compile_menu,independent_values,local_economics,context_from_menus
from phase4_joint import prepare


def complete_world(scenario,menus,device='cpu'):
    if len(menus)!=len(scenario.items):raise ValueError('Supply each product menu in all three price regimes.')
    for item,regimes in zip(scenario.items,menus):
        if len(regimes)!=3:raise ValueError('Supply three posted price regimes per product.')
        for price,menu in zip(item.prices,regimes):
            if menu['model']!='pack' and abs(float(menu['base_price'])-price)>1e-8*max(1.,abs(price)):
                raise ValueError('Menu base prices must match the scenario posted-price vector used for holding costs and price anchoring.')
    w=value_world([scenario],device,baseline='exact')
    w['context']=context_from_menus(w,menus)
    compiled=[compile_menu(m,it.capacity,it.order_multiple) for it,m in zip(scenario.items,menus)]
    count=max(len(m['quantities']) for m in compiled);j=len(compiled);grid=w['base_values'].shape[-1]
    q=torch.zeros((1,j,count),device=device);cash=torch.zeros((1,j,3,count),device=device,dtype=torch.float64)
    valid=torch.zeros((1,j,3,count),device=device,dtype=torch.bool)
    for k,menu in enumerate(compiled):
        a=len(menu['quantities']);q[0,k,:a]=menu['quantities'].to(device)
        cash[0,k,:,:a]=menu['cash'].to(device);valid[0,k,:,:a]=menu['action_valid_by_regime'].to(device)
    stocks=torch.arange(grid,device=device).float()[None].expand(j,-1)*.5
    state_valid=stocks<=w['context'][0,:,5,None]+1e-8
    values,counts,_=independent_values(w['context'][0],q[0],cash[0]/w['money'][0,:,None,None],valid[0],stocks,state_valid)
    w.update(quantities=q,cash=cash,action_valid_by_regime=valid,action_valid=valid.any(2),
        pack_counts=torch.zeros((1,j,count,2),device=device),base_values=values[None],base_trips=counts[None])
    return w,dict(labels=[v['labels'] for v in compiled],pack_sizes=[v['pack_sizes'] for v in compiled],
        source_breaks=[v['source_breaks'] for v in compiled])


def prepare_complete(w):
    """Small-basket simulator with full cash costs, shared-K and regime masks."""
    if 'cash' not in w:raise ValueError('Full cash menu world required.')
    m=prepare(w);local=local_economics(m['expanded'],m['stocks'],m['prices'])
    costs=[];valid=[]
    for item in range(w['money'].shape[1]):
        ids=m['actions'][:,item][None].expand(len(m['stocks']),-1)
        costs.append(torch.gather(local['cost'][:,item],1,ids))
        valid.append(torch.gather(local['feasible'][:,item],1,ids))
    cost=torch.stack(costs).sum(0)+w['shared'][0]*(m['actions']>0).any(-1)[None]
    m['cost']=cost.reshape(3,m['s'],m['a']);m['valid']=torch.stack(valid).all(0).reshape_as(m['cost'])
    return m

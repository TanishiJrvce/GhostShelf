"""CPU-only Part C. Fixed64 training states, best2b, no selection worlds.

Distances use literal fixed-scaled head inputs, including phi's separate
condition route. Gauge-fixed target and network ratios are compared on the
same shared support. Native (pre-canonicalization) network deltas and a
gate-augmented distance are retained as interpretive controls.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import phase4_runtime as rt
from phase4_scaling_copies import make,OUT as OLD
from phase4_overfit_sweep_data import prepare,predictions
from phase4_menu_economics import local_economics
from phase4_single import normalize_context

OUT=rt.OUT/'projection_distillation/convergence_information/C'


def scaled(layer,x):
    return torch.maximum(torch.minimum(x,layer.high),layer.low)/layer.scale


def stats(x):
    x=np.asarray(x,dtype=float);finite=np.isfinite(x)
    result=dict(count=len(x),finite_count=int(finite.sum()),positive_infinity=int(np.isposinf(x).sum()))
    for q,name in ((.5,'median'),(.9,'p90'),(.99,'p99'),(1.,'max')):
        value=float(np.quantile(x,q)) if len(x) and finite.all() else None
        result[name]=value
    if len(x) and not finite.all():result['finite_only']={n:float(np.quantile(x[finite],q)) for q,n in ((.5,'median'),(.9,'p90'),(.99,'p99'),(1.,'max'))} if finite.any() else {}
    return result


def divide(a,b):
    if b==0:return 0. if a==0 else float('inf')
    return float(a/b)


def safe(x):
    if isinstance(x,dict):return {str(k):safe(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [safe(v) for v in x]
    if isinstance(x,(float,np.floating)) and not np.isfinite(x):return '+infinity' if x>0 else '-infinity'
    if isinstance(x,np.generic):return x.item()
    return x


def describe(meta,w,stock,price):
    c=w['context'][0].double().numpy();sigma=float(w['sigma'][0]);k=float(w['shared'][0]);usage=c[:,4]
    kinds=('flat','case','all_units','incremental','pack')
    return dict(meta=meta,stock=stock[0].tolist(),current_cover=(stock[0].numpy()/usage).tolist(),
        usage=usage.tolist(),capacity=c[:,5].tolist(),shared_K=k,sigma=sigma,K_over_sigma=k/sigma,
        product_money=w['money'][0].tolist(),line_cost_context=c[:,1].tolist(),holding_rate=c[:,2].tolist(),
        shortage_cost_context=c[:,3].tolist(),price_regime=int(price[0]),posted_relative_prices=c[:,15:18].tolist(),
        price_transition=w['transition'][0].tolist(),menu_kind=[kinds[int(np.argmax(row[27:32]))] for row in c],
        quantities=w['quantities'][0].tolist(),cash=w['cash'][0].tolist(),context=c.tolist())


def differences(a,b):
    names=('stock','current_cover','usage','capacity','shared_K','sigma','K_over_sigma','product_money',
        'line_cost_context','holding_rate','shortage_cost_context','price_regime','posted_relative_prices',
        'price_transition','menu_kind','quantities','cash','context')
    out={}
    for name in names:
        if a[name]!=b[name]:
            if name in ('cash','context'):
                aa=np.asarray(a[name]);bb=np.asarray(b[name]);out[name]=dict(a_shape=list(aa.shape),b_shape=list(bb.shape),
                    max_abs_difference=float(abs(aa-bb).max()) if aa.shape==bb.shape else None)
            else:out[name]=dict(a=a[name],b=b[name])
    return out


def pairs(entries,gate_augmented=False,match_product=True):
    results=[];unmatched=[]
    for i,a in enumerate(entries):
        candidates=[]
        for j,b in enumerate(entries):
            if i==j or (match_product and a['product']!=b['product']):continue
            if not match_product and a['state']==b['state']:continue
            shared=sorted(set(a['support']).intersection(b['support']))
            if not shared:continue
            ai=[a['support'].index(k) for k in shared];bi=[b['support'].index(k) for k in shared]
            distance=np.linalg.norm(a['input'][ai]-b['input'][bi],axis=1)
            if not np.allclose(distance,distance[0],rtol=1e-7,atol=1e-12):raise RuntimeError('Shared-support input distances unexpectedly vary with query')
            d=float(distance[0]);d=float(np.hypot(d,a['gate']-b['gate'])) if gate_augmented else d
            candidates.append((d,j,ai,bi,shared))
        if not candidates:unmatched.append(dict(state=a['state'],product=a['product']));continue
        d,j,ai,bi,shared=min(candidates,key=lambda r:(r[0],r[1]));b=entries[j]
        weights=(a['prob'][ai]+b['prob'][bi])/2;mass=float(weights.sum())
        weight=weights/mass if mass>0 else np.zeros_like(weights)
        target=a['target'][ai]-b['target'][bi];network=a['network'][ai]-b['network'][bi];native=a['native'][ai]-b['native'][bi]
        plain=float(np.sqrt(np.mean(target**2)));weighted=float(np.sqrt(np.sum(weight*target**2)))
        netplain=float(np.sqrt(np.mean(network**2)));netweighted=float(np.sqrt(np.sum(weight*network**2)))
        nativeplain=float(np.sqrt(np.mean(native**2)));nativeweighted=float(np.sqrt(np.sum(weight*native**2)))
        results.append(dict(state=a['state'],neighbor=b['state'],product=a['product'],neighbor_product=b['product'],input_distance=d,shared_support=shared,
            shared_exact_mass_a=float(a['prob'][ai].sum()),shared_exact_mass_b=float(b['prob'][bi].sum()),
            target_plain_delta_RMS=plain,target_exact_weighted_delta_RMS=weighted,
            network_plain_delta_RMS=netplain,network_exact_weighted_delta_RMS=netweighted,
            target_plain_ratio=divide(plain,d),target_exact_weighted_ratio=divide(weighted,d),
            network_plain_ratio=divide(netplain,d),network_exact_weighted_ratio=divide(netweighted,d),
            native_network_plain_ratio=divide(nativeplain,d),native_network_exact_weighted_ratio=divide(nativeweighted,d),
            target_over_network_plain=divide(plain,netplain),target_over_network_exact_weighted=divide(weighted,netweighted),
            query_target_ratios=[divide(abs(v),d) for v in target],query_network_ratios=[divide(abs(v),d) for v in network]))
    return results,unmatched


def summarize(rows,descriptions):
    columns=('target_plain_ratio','target_exact_weighted_ratio','network_plain_ratio','network_exact_weighted_ratio',
        'native_network_plain_ratio','native_network_exact_weighted_ratio','target_over_network_plain','target_over_network_exact_weighted')
    result=dict(distributions={k:stats([r[k] for r in rows]) for k in columns},
        scalar_shared_query_distribution=dict(target=stats([x for r in rows for x in r['query_target_ratios']]),
                                              network=stats([x for r in rows for x in r['query_network_ratios']])))
    for mode in ('plain','exact_weighted'):
        top=[];seen=set()
        for r in sorted(rows,key=lambda r:r[f'target_{mode}_ratio'],reverse=True):
            identity=tuple(sorted(((r['state'],-1 if r['product'] is None else r['product']),
                (r['neighbor'],-1 if r['neighbor_product'] is None else r['neighbor_product']))))
            if identity in seen:continue
            seen.add(identity);top.append(r)
            if len(top)==5:break
        result[f'top5_{mode}']=[dict(pair=r,a=descriptions[r['state']],b=descriptions[r['neighbor']],
            differences=differences(descriptions[r['state']],descriptions[r['neighbor']])) for r in top]
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(1);data=prepare();f=data['fields'];batch=data['batch'];actor,_=make('2b')
    path=OLD/'2b_lr1e-03/checkpoint_002000.pt';state=torch.load(path,weights_only=True,map_location='cpu');actor.load_state_dict(state['state_dict'])
    canonical_g,canonical_p=predictions(actor,data);w=batch['world'];local=local_economics(w,batch['stock'],batch['price'])
    features=actor.features(w,batch['stock'],batch['price'],local);global_=features[:,:64];condition=features[:,64:].reshape(64,3,3)
    context=normalize_context(w['context'].reshape(-1,32)).reshape(64,3,32)
    k=w['shared'].double()/w['sigma'].double();gate=k/(1+k)
    gphysical=actor.cover_features(f['minima']).double()
    # G's original cover transform is float64, unlike phi's float32 helper.
    m=f['minima'];gphysical=torch.stack((torch.log1p(m),m/(1+m),torch.sin(2*torch.pi*m),torch.cos(2*torch.pi*m)),-1)
    gx=scaled(actor.head[0],torch.cat((global_[:,None].expand(64,m.shape[1],64),gphysical),-1))
    native_g=actor.coupling(features,m,gate);g_entries=[];p_entries=[];descriptions=[]
    for i,(meta,world,target,geometry,stock,price) in enumerate(data['rows']):
        descriptions.append(describe(meta,world,stock,price));mask=f['gmask'][i]
        g_entries.append(dict(state=i,product=None,input=gx[i,mask].numpy(),support=[(float(x),) for x in m[i,mask]],
            target=f['gtarget'][i,mask].numpy(),network=canonical_g[i,mask].numpy(),native=native_g[i,mask].numpy(),
            prob=f['gprob'][i,mask].numpy(),gate=float(gate[i])))
    for item in range(3):
        cover=torch.zeros_like(f['ph']);cover[:,item]=f['ph'][:,item]
        native=actor.phi_selected(features,context,cover,f['pm'][:,item],gate)[:,item]
        p=f['pm'].shape[-1]
        x=torch.cat((global_[:,None].expand(64,p,64),context[:,item,None].expand(64,p,32),
            actor.cover_features(f['ph'][:,item]),actor.cover_features(f['pm'][:,item])),-1)
        x=scaled(actor.phi[0],x);cond=scaled(actor.phi_condition,condition[:,item])
        x=torch.cat((x,cond[:,None].expand(64,p,3)),-1)
        for i in range(64):
            mask=f['pmask'][i,item]
            p_entries.append(dict(state=i,product=item,input=x[i,mask].double().numpy(),
                support=[(float(a),float(b)) for a,b in zip(f['pm'][i,item,mask],f['ph'][i,item,mask])],
                target=f['ptarget'][i,item,mask].numpy(),network=canonical_p[i,item,mask].numpy(),native=native[i,mask].numpy(),
                prob=f['pprob'][i,item,mask].numpy(),gate=float(gate[i])))
    results={};all_pairs={}
    for name,entries in (('G',g_entries),('phi',p_entries)):
        rows,unmatched=pairs(entries);all_pairs[name]=rows
        results[name]=dict(summarize(rows,descriptions),unmatched_states=unmatched,nearest_pairs=len(rows))
        if name=='phi':results[name]['per_product']={str(j):summarize([r for r in rows if r['product']==j],descriptions) for j in range(3)}
        adjusted,miss=pairs(entries,True);results[name]['gate_augmented_control']=summarize(adjusted,descriptions)
    pooled,unmatched=pairs(p_entries,match_product=False)
    results['phi']['cross_product_control']=dict(summarize(pooled,descriptions),nearest_pairs=len(pooled),unmatched_states=unmatched,
        convention='Phi weights are shared across products, so permit another product index in the nearest other STATE. Original per-product-index results remain reported separately.')
    all_pairs['phi_cross_product']=pooled
    spec=dict(checkpoint=str(path),checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),states=64,
        input_metric='Euclidean distance after fixed physical clamping/scaling. No data-statistic standardization. Phi includes its separate3-dimensional exact-condition input.',
        pairing='For each state and product (phi), nearest other state sharing at least one feasible query: same m for G, same(m,h_j) for phi. Product index matched. Self excluded.',
        plain_delta='RMS target difference over shared queries',weighted_delta='RMS with arithmetic mean endpoint exact query probabilities, normalized on shared support. Shared endpoint masses are reported.',
        scalar_ratios='Absolute target/network delta per shared query divided by pair input distance also reported.',
        units='Realized sigma-unit potentials in the same stored canonical gauge',
        caveats=['G canonicalization absorbs per-product phi means and anchors at maximum runout; phi is centered over feasible own-cover categories. These operations depend on supports, not just a single head query.',
                 'Free projection potentials need not be uniquely identified by basket probabilities even after this gauge convention. High coordinate steepness alone is not proof of missing economic information.',
                 'Native network deltas before canonicalization and gate-augmented input distances are controls. The known K/sigma gate is outside the hidden head input.',
                 'The exact-condition cycle feature is expected time through the next reorder from the current state, not a steady-state average cycle length.'],
        selection_worlds_used=False,G_input_coordinates=68,phi_input_coordinates=107)
    rt.dump(OUT/'specification.json',spec);rt.dump(OUT/'results.json',safe(results));rt.dump(OUT/'pairs.json',safe(all_pairs));rt.dump(OUT/'states.json',descriptions)
    lines=['# Part C — head information audit','',
        'Correction: previous width experiments enlarged only the G/phi hidden heads. Item, pool, condition_item and condition_pool stayed width64; overall/trunk capacity was not tested. SiLU is rejected for the new runs. No production change.','',
        '## Exact input path','',
        'Each product supplies32 normalized primitive/menu descriptors;3 current-stock features(stock/capacity, bounded cover, log1p cover);3 price-regime indicators; relative money scale;48 menu-embedding summaries; and5 independent-policy/menu summaries. These92 coordinates pass through item92→64→64(tanh).',
        'Each feasible menu action has5 tokens(quantity/capacity, post-consumption stock/capacity, asinh relative immediate cost/sigma, asinh relative independent Q/sigma, shortage/usage), embedded5→16→16(tanh). Mean/min/max over feasible actions give the48 menu coordinates; all listings and tiers remain in the cash tensors.',
        'Across ALL products, item embeddings are pooled by coordinatewise MEAN, MIN and MAX:3×64=192 coordinates. Add10 globals: log1p(K/sigma), log(sigma/mean product money), log1p(product count), bounded earliest CURRENT cover,3 probabilities in the current price-transition row, and3 price-regime indicators. This is the202-feature pool input; pool202→64→64(tanh).',
        'A second route embeds each product’s32 descriptors plus3 exact independent-policy features(reorder probability, log1p expected time through next reorder, log1p current cover):35→64→64(tanh). Mean/min/max across products feed condition_pool192→64(linear). That residual is ADDED to the first pooled64-vector; the combined latent is not bounded by tanh.',
        'G takes that64-vector plus4 features of the candidate earliest POST-ORDER runout m: log1p(m),m/(1+m),sin(2pi m),cos(2pi m). G has NO direct per-product stock/context/condition input outside the pooled summary. Its raw output is anchored by subtracting the same head at m=0 and multiplied by(K/sigma)/(1+K/sigma).',
        'Phi takes the same64-vector, its OWN32 descriptors,4 own POST-ORDER cover features and4 earliest-runout features(104 coordinates). Its OWN3 exact conditions pass through a separate3→64 linear route added before its first tanh. Other products reach phi through the pooled64-vector; other candidate covers enter directly only through the earliest runout. Price regime is in the pooled route and affects exact conditions/local menu summaries.','',
        '## Ratio definition and limitations','',spec['input_metric'],spec['pairing'],spec['plain_delta']+'; '+spec['weighted_delta'],*spec['caveats'],'',
        '## Distributions','', '| Head | Quantity | Median | P90 | P99 | Max |','|:---|:---|---:|---:|---:|---:|']
    for name,result in results.items():
        for field,distribution in result['distributions'].items():
            values=[distribution[k] for k in ('median','p90','p99','max')]
            lines.append('| '+name+' | '+field+' | '+' | '.join('undefined/infinite' if v is None else f'{v:.7g}' for v in values)+' |')
    lines+=['','## Phi by product','', '| Product | Quantity | Median | P90 | P99 | Max |','|---:|:---|---:|---:|---:|---:|']
    for item,result in results['phi']['per_product'].items():
        for field,distribution in result['distributions'].items():
            values=[distribution[k] for k in ('median','p90','p99','max')]
            lines.append('| '+item+' | '+field+' | '+' | '.join('undefined/infinite' if v is None else f'{v:.7g}' for v in values)+' |')
    for name,result in results.items():
        for mode in ('plain','exact_weighted'):
            lines += ['',f'## {name} five steepest {mode} pairs','']
            for entry in result[f'top5_{mode}']:
                r=entry['pair'];lines += [f"State{r['state']} vs{r['neighbor']}, product{r['product']}, distance{r['input_distance']:.7g}, target ratio{r[f'target_{mode}_ratio']:.7g}, network ratio{r[f'network_{mode}_ratio']:.7g}.",
                    '```json',json.dumps(entry['differences'],indent=2),'```','']
    lines+=['Full per-product distributions, every directed pair/shared support and all raw state/menu descriptors are in results.json, pairs.json and states.json. No selection worlds were evaluated.']
    path=rt.ROOT/'docs/phase4_information_audit.md';path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(safe({name:r['distributions'] for name,r in results.items()})),flush=True)


if __name__=='__main__':main()

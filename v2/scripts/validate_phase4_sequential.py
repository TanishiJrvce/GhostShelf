"""Independent full-menu probability and 52-week distribution diagnostics.

Final seeds are separate from training, selection and the recovery pilot.
No planner refinement is applied to the neural actor. Enumerating actions is
confined to this small-basket reference test, never the scalable decoder.
"""
import argparse, hashlib, json, time
import numpy as np
import torch
import phase4_runtime as rt
from phase4_worlds import scenarios
from phase4_menu_inputs import scenario_menus
from phase4_complete_world import complete_world, prepare_complete
from phase4_complete_reference import solve_reference
from phase4_sequential_actor import SequentialTripPolicy
from phase4_basket import take_world


def advance(m, mass, policy):
    local=np.zeros_like(mass)
    for r in range(3):
        np.add.at(local[r],m['next_indices'].ravel(),(mass[r,:,None]*policy[r]).ravel())
    return m['price_transition'].T@local


@torch.no_grad()
def check(scenario, menus, actor, horizon):
    reference=solve_reference(scenario,menus)
    world,_=complete_world(scenario,menus,'cpu');m=prepare_complete(world)
    lookup={tuple(a):i for i,a in enumerate(m['actions'].tolist())}
    columns=[lookup[tuple(a)] for a in reference['action_indices']]
    values=[]
    for ids in torch.arange(len(m['stocks'])).split(32):
        d=actor.distribution(take_world(m['expanded'],ids),m['stocks'][ids],m['prices'][ids])
        values.append(actor.log_prob(d,m['actions'][None].expand(len(ids),-1,-1)).double().exp())
    q=torch.cat(values).reshape(3,m['s'],-1).numpy()[:,:,columns]
    p=reference['policy'];norm_error=float(abs(q.sum(-1)-1).max())
    if not np.isfinite(q).all() or norm_error>1e-5 or q[~reference['valid']].sum()>1e-8:
        raise RuntimeError('Neural probabilities violate normalization or menu support.')
    # Explicit float-rounding normalization, with its size recorded; no clipping.
    q=q/q.sum(-1,keepdims=True)
    tv=abs(p-q).sum(-1)/2
    cost_error=float(abs(m['cost'][:,:,columns].numpy()-reference['cost'])[reference['valid']].max())
    if cost_error>1e-5:raise RuntimeError('Tensor and independent menu economics disagree.')
    mass=np.full(p.shape[:2],1/(3*m['s']));neural_mass=mass.copy()
    rows=[]
    for week in range(1,horizon+1):
        exact_trips=float((mass[:,:,None]*p*reference['trip']).sum())
        neural_trips=float((neural_mass[:,:,None]*q*reference['trip']).sum())
        exact_units=(mass[:,:,None,None]*p[:,:,:,None]*reference['quantities']).sum((0,1,2))
        neural_units=(neural_mass[:,:,None,None]*q[:,:,:,None]*reference['quantities']).sum((0,1,2))
        rows.append(dict(week=week,trip_error=neural_trips-exact_trips,
                         units_error=(neural_units-exact_units).tolist(),occupied_action_tv=float((mass*tv).sum())))
        mass=advance(reference,mass,p);neural_mass=advance(reference,neural_mass,q)
        rows[-1]['state_tv']=float(abs(mass-neural_mass).sum()/2)
    return dict(products=len(scenario.items),mean_action_tv=float(tv.mean()),p95_action_tv=float(np.quantile(tv,.95)),
        max_normalization_error=norm_error,max_menu_cost_error=cost_error,reference_iterations=reference['iterations'],
        sequence_initialization='Uniform over declared stock and price states; both policies identical initially.',sequence=rows,
        annual_trip_error=sum(r['trip_error'] for r in rows))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['dry','full'],required=True)
    ap.add_argument('--snapshot',required=True);args=ap.parse_args()
    torch.set_num_threads(1);started=time.perf_counter()
    snapshot=rt.ROOT.parent/args.snapshot;output=rt.OUT/'sequential_v1'/args.stage;output.mkdir(parents=True,exist_ok=True)
    manifest=dict(status='RUNNING',candidate_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                  actor_only=True,planner_refinement=False,decoder_frozen=False,stage=args.stage)
    rt.dump(output/'manifest.json',manifest)
    try:
        saved=torch.load(snapshot,weights_only=True,map_location='cpu');actor=SequentialTripPolicy(saved['width'])
        actor.load_state_dict(saved['state_dict']);actor.eval();rows=[]
        count=1 if args.stage=='dry' else 16
        for j in (2,3):
            seed=(926091 if args.stage=='dry' else 936091)+j
            for i,s in enumerate(scenarios(count,j,seed,small=True)):
                menus=scenario_menus(s)
                # Exercise actual extended menus in both dry and full tests.
                if i%4==0:
                    for item,product in zip(s.items,menus):
                        for regime,menu in enumerate(product):
                            if menu['model'] in ('incremental','all_units'):
                                menu['breaks']=[.5,item.capacity-.5]
                                menu['discounts']=[item.prices[regime]*item.discount_fraction/2]*2
                            elif menu['model']=='pack' and item.capacity>=3:
                                menu['packs'].append(dict(quantity=3.,cost=item.prices[regime]*2.4))
                row=check(s,menus,actor,52);row.update(world=i,seed=seed);rows.append(row)
                rt.dump(output/f'world_{j}_{i}.json',row)
                print(json.dumps({k:row[k] for k in ('products','world','mean_action_tv','annual_trip_error')}),flush=True)
        manifest.update(status='COMPLETE',worlds=len(rows),seconds=time.perf_counter()-started,
                        accuracy_decision='Diagnostics; assess downstream budgets separately. COMPLETE is not an accuracy PASS.')
    except BaseException as error:manifest.update(status='FAILED',error=str(error));raise
    finally:rt.dump(output/'manifest.json',manifest)


if __name__=='__main__':main()

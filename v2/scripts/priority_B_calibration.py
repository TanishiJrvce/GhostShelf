"""Prior matching, fine-grid sensitivity and randomized-rank calibration on CPU."""
from pathlib import Path
from collections import Counter
import json,time
import numpy as np
from phase4_exact import Item,Scenario
from phase5_decoder_interface import decoder_from_config
from phase5_grid_inference import posterior
from run_phase5_population import one_store,summary,write_json,OUT as POP

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/priority_diagnostics';OUT.mkdir(parents=True,exist_ok=True)
def extras(row):
    grid=np.array(row['candidates']);scores=np.array(row['scores']);p=posterior(scores[None],grid,row['truth']);w=p['weights'][0];low=p['low'][0];high=p['high'][0]
    mass=[float(w[(grid[:,d]>=low[d])&(grid[:,d]<=high[d])].sum()) for d in range(3)]
    rng=np.random.default_rng(9000631+row['index']);ranks=[]
    for d in range(3):
        value=row['truth'][d];ranks.append(float(w[grid[:,d]<value].sum()+rng.random()*w[grid[:,d]==value].sum()))
    return mass,ranks
def main():
    start=time.perf_counter();folder=OUT/'B_prior_matched';folder.mkdir(exist_ok=True);rows=[];masses=[];ranks=[]
    for index in range(100):
        row=one_store(index,156,.999,truth_prior='uniform');m,u=extras(row);rows.append(row);masses.append(m);ranks.append(u);write_json(folder/f'store_{index:03d}.json',row)
        if index%10==9:print(json.dumps(dict(prior_matched_stores=len(rows),seconds=time.perf_counter()-start)),flush=True)
    result=dict(scope='100 distinct exact two-product worlds; true K and both consumptions drawn from the same discrete inference priors; nuisance primitives known',
        metrics=summary(rows,'unpooled'),mean_actual_interval_posterior_mass=np.mean(masses,0).tolist(),
        randomized_PIT_central90_fraction=((np.array(ranks)>=.05)&(np.array(ranks)<=.95)).mean(0).tolist(),
        prior_K_grid=np.arange(0,4.01,.5).tolist(),prior_K_mass=[1/9]*9,true_K_counts=dict(Counter(r['truth'][2] for r in rows)),
        interpretation='Discrete central intervals can contain more than90 percent posterior mass, especially point masses. Randomized PIT is a separate calibration diagnostic, not an altered interval or gate. n100 cannot establish universal calibration.',seconds=time.perf_counter()-start)
    write_json(OUT/'B3_prior_matched.json',result);print(json.dumps(result),flush=True)
    fine=[]
    for index in range(4):
        row=rows[index];spec=row['scenario'].copy();spec['items']=tuple(Item(**x) for x in spec['items']);scenario=Scenario(**spec);decoder=decoder_from_config(dict(backend='exact'),scenario)
        oldgrid=np.array(row['candidates']);cs=[np.unique(oldgrid[:,d]).tolist() for d in (0,1)]
        for spacing in (.5,.25,.1):
            K=np.linspace(0,4,round(4/spacing)+1);grid=np.array([(a,b,k) for a in cs[0] for b in cs[1] for k in K]);scores=np.array([decoder.log_likelihood(row['history'],dict(consumption=[a,b],K=float(k))) for a,b,k in grid]);p=posterior(scores[None],grid,row['truth'])
            fine.append(dict(world=index,spacing=spacing,prior='Uniform over displayed discrete grid0..4',truth=row['truth'],mean=p['mean'][0].tolist(),signed_bias=(p['mean'][0]-row['truth']).tolist(),low=p['low'][0].tolist(),high=p['high'][0].tolist(),coverage=p['coverage'][0].tolist(),width=(p['high'][0]-p['low'][0]).tolist()))
    write_json(OUT/'B2_fine_grid.json',dict(rows=fine,could_detect='Grid sensitivity in these4 histories; only4worlds cannot estimate90 percent population coverage. Grid refinement changes endpoint atom masses as well as resolution.'))
    prior=np.exp(-.5*((np.arange(0,4.01,.5)-2)/1.)**2);prior/=prior.sum()
    inventories=[]
    for label,path in [('phase5_beta098',POP/'full/summary.json'),('phase5_beta0999',POP/'beta_0p999/full/summary.json')]:
        if path.exists():
            r=json.loads(path.read_text());inventories.append(dict(benchmark=label,stores=r['stores'],true_K_counts=dict(Counter(x['truth'][2] for x in r['rows'])),generating_prior=prior.tolist(),inference_prior=[1/9]*9,mismatch=True,note='Same seeded populations across beta variants; not independent samples.'))
    for label,path in [('Phase4_selection',ROOT/'results/p4/extended_runout_history/selection/step_000200.json'),('composite_pilot',ROOT/'results/p5/composite_validation/pilot')]:
        if path.is_dir():values=[json.loads(p.read_text())['K'] for p in path.glob('world_*.json')]
        else:values=[x['truth'][1] for x in json.loads(path.read_text())['worlds']]
        inventories.append(dict(benchmark=label,true_K_counts=dict(Counter(values)),generating_prior=[1/9]*9,inference_prior=[1/9]*9,mismatch=False))
    write_json(OUT/'B1_prior_inventory.json',dict(benchmarks=inventories,note='Inventory covers active available recovery families; selection/checkpoint repeats are not new populations. Legacy calibration artifacts need separate provenance audit; not assumed covered.'))
    print(json.dumps(dict(fine_grid=fine,seconds=time.perf_counter()-start)),flush=True)
if __name__=='__main__':main()

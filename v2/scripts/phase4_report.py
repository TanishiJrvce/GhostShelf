"""Standalone Phase 4 scientific figures and a compact results gallery."""
import json,html,csv
from pathlib import Path
from phase1_plot import render

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/p4'


def read(name):return json.loads((OUT/name).read_text())


def chart(name,title,xlabel,ylabel,series):
    path=OUT/(name+'_plot.json');path.write_text(json.dumps(dict(title=title,xlabel=xlabel,ylabel=ylabel,series=series,reference_x=[])),encoding='utf-8');render(path)


def build():
    single=read('single_v1.json');basket=read('basket_v1.json');sequence=read('sequence_v1.json');theory=read('reference_theory.json')
    cal=read('single_refinement_calibration.json');bcal=read('basket_calibration.json')
    chart('P4_single_accuracy','Single-product held-out accuracy','Soft policy refinement layers','Action probability TV',
        [dict(label=label,points=[(r['refinements'],r['metrics'][key]) for r in cal['profile']]) for label,key in [('Mean','mean_tv'),('95th percentile','percentile95_tv')]])
    chart('P4_basket_accuracy','Whole-trip validation: learned actor and planning refinement','Joint policy refinement layers','Action probability TV',
        [dict(label=f'{j} products: {label}',points=[(int(depth),row['by_products'][str(j)][key]) for depth,row in bcal['summary'].items() if int(depth)>=0])
            for j in (2,3) for label,key in [('mean','mean_tv'),('95th percentile','percentile95_tv')]])
    chart('P4_eoq','Inventory economics: order size and usage','Weekly potential usage','Mean positive order',
        [dict(label=label,points=[(r['usage'],r[key]) for r in theory['scaling']]) for label,key in [('Square-root theory','theory_order'),('Exact simulated buyer','simulated_order')]])
    sequence_rows=[]
    for name,row in [('Single product',sequence['single']),('Two products',sequence['basket_by_products']['2']),('Three products',sequence['basket_by_products']['3'])]:
        sequence_rows.append(f'| {name} | {row["mean_pattern_tv"]:.5f} | {row["mean_gap_tv"]:.5f} | {row["mean_quantity_tv"]:.5f} | {row["mean_absolute_trip_frequency_error"]:.5f} |')
    s=single['refined'];b=basket['refined']['by_products'];depth=basket['selected_refinement_steps']
    refinement_description='adaptive: stop at maximum per-state policy TV change ≤1e-7, with a failure after 100 iterations' if depth<0 else str(depth)
    text=f'''# Phase 4 — simulation decoder

The exact inventory reference, neural single-product warm start and whole-trip maximum-entropy policy are built. Action-probability and purchase-sequence V1 gates pass **for the hybrid decoder in its tested domain**. No real purchase rows trained the decoder.

## What is frozen and what is supported

Single-product inference uses a 96-unit smooth value network trained on 4,096 exact synthetic settings, followed by three differentiable soft policy-evaluation layers. Its untouched 512-setting test has mean action-distribution TV {s['mean_tv']:.5f} and setting 95th percentile {s['percentile95_tv']:.5f}. Every schedule class passes the same 0.03/0.10 criteria. The network alone fails, with mean TV {single['pure_neural']['mean_tv']:.5f}; refinement is part of the deployed decoder, not an omitted detail.

The whole-trip policy pays one shared K, per-product line costs and exact menu cash costs. Its joint mixture distribution is normalized over whole baskets, so sigma rewards joint action entropy rather than entropy of a latent mixture label. Model-based maximum-entropy RL uses simulated transitions and its own soft policy improvements; no independent joint-oracle policy is a training label. Joint refinement is {refinement_description}. Fixed-depth diagnostics are shown in the gallery, while the deployed small-basket planner uses its own convergence criterion. The earlier fixed-depth test failure is preserved under `revisions/basket_replay_v2`.

On 32 untouched two-product worlds, refined mean TV is {b['2']['mean_tv']:.6f} (p95 {b['2']['percentile95_tv']:.6f}); on 32 three-product worlds it is {b['3']['mean_tv']:.6f} (p95 {b['3']['percentile95_tv']:.6f}). The scalable neural actor alone {'passes' if basket['raw_actor']['passed'] else 'fails'} V1. **Joint refinement enumerates small baskets and does not establish scalable large-basket accuracy.** The frozen API flags raw-actor predictions and basket sizes outside the tested domain. Do not fit full Iowa or retail baskets through the raw actor as if V1 had passed for them. No conditional-on-observed-trip fallback was introduced.

## Sequence validation

Each setting uses 512 independent 156-week paths, discards 52 burn-in weeks, and shares random numbers between exact and decoder simulations. The checks retain joint purchase patterns across consecutive weeks, each product's order gaps, quantities and trip frequency. Identity and deliberately wrong-policy controls are recorded.

| Setting | Mean joint pattern TV | Mean gap TV | Mean quantity TV | Absolute trip-frequency error |
|---|---:|---:|---:|---:|
{chr(10).join(sequence_rows)}

The sequence gate is mean TV ≤0.05, setting p95 ≤0.15 for each distribution, and mean absolute trip-frequency error ≤0.03; two- and three-product groups must each pass. This is additional to action-probability V1 and does not rely on average cost alone.

## Economic and numerical conventions

Purchases arrive before weekly potential usage. Fulfilled consumption is min(potential usage, stock plus purchases); unfulfilled usage incurs shortage cost and is lost. Stock therefore always satisfies next stock = current stock + purchases − fulfilled consumption. Capacity applies immediately after delivery. Holding cost is a weekly rate times current base unit price times end stock. Beta is 0.999. Price expectations are an explicit three-state transition matrix, including constant, persistent Markov and announced temporary-cut regimes.

Menus include flat units, case multiples, all-unit breaks, incremental discounts and distinct pack compositions. Two pack combinations with equal physical content remain separate economic alternatives. Whole units/cases/packs supply focal quantities; no unestimated round-number preference is inserted. Money is normalized by a product's base unit price, and all cash costs and sigma must be rescaled together. The exact reference uses a 0.5-unit physical stock grid. Tensor policy evaluation interpolates off-grid successor stocks, retaining consumption gradients. Feasible-action boundaries remain economic discontinuities.

The exact solver reproduces square-root order-size scaling, weekly fast-product ordering, bunching at a discounted tier and shared-cost bundling. Full evidence is in `reference_theory.json`.

## Training ranges and limitations

Single-product capacity 4–12, potential usage 0.5–4 (at most half capacity in sampled worlds), K 0–4, line cost 0–1, weekly holding rate 0.02–0.2, shortage cost 4–30, sigma 0.02–0.5, relative prices 0.7–1.3, five menu types, three price states and beta 0.999. Exact small-basket tests use 2–3 products, capacity 2–4, usage 0.5–2, common K 0–4, sigma 0.05–0.3 and base product prices 0.8–1.2. Baseline single-product capacity below four is an extrapolation explicitly covered only through these small-basket tests. A range flag is not a guarantee that every in-range combination is accurate.

Model parameters remain frozen during future inference. Out-of-range predictions carry flags; impossible stock and invalid prices/costs raise errors. Joint reference workspaces have a declared memory budget instead of silently removing feasible actions. Large-basket actor accuracy remains a substantive limitation of this build. Phase 5 and real-data inference have not started.

## Reproducibility

Run `python v2/scripts/run_phase4.py --stage finalize --resume` to repeat CPU checks, held-out sequence validation, provenance checks, report generation and freezing using the saved simulation-trained weights. The isolated PyTorch/CUDA dependency was installed with owner approval. CPU checks precede GPU work, and the training probes record runtime and memory in the linked JSON artifacts. Reference recovery data must always come from `phase4_exact.solve`, never the neural decoder.
'''
    (ROOT/'docs/phase4_report.md').write_text(text,encoding='utf-8')
    claims=[
        dict(id='P4_theory',claim='The exact synthetic reference reproduces scaling, weekly ordering, tier mass and bundling.',claim_level='ESTABLISHED',scope='Declared synthetic examples',evidence='reference_theory.json'),
        dict(id='P4_single',claim='The refined single-product decoder passes probability and sequence V1.',claim_level='ESTABLISHED',scope='Held-out simulated settings and reported parameter range',evidence='single_v1.json;sequence_v1.json'),
        dict(id='P4_small_basket',claim='The hybrid whole-trip decoder passes V1 on small baskets.',claim_level='ESTABLISHED',scope='Two/three products, capacity2–4, with joint planning refinements',evidence='basket_v1.json;sequence_v1.json'),
        dict(id='P4_scalable_actor',claim='The raw scalable actor is accurate enough for full-market inference.',claim_level='NOT ESTABLISHED',scope='Larger baskets; raw actor separately fails small-basket probability V1',evidence='basket_v1.json'),
        dict(id='P4_consumption',claim='Real consumption expansion has been separated from repackaging.',claim_level='NOT ESTABLISHED',scope='No real-data inference or recovery has been run',evidence='frozen_decoder.json')]
    with (OUT/'claims_register.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(claims[0]));writer.writeheader();writer.writerows(claims)
    figures=['P4_eoq.svg','P4_single_accuracy.svg','P4_basket_accuracy.svg']
    links=['reference_theory.json','single_v1.json','single_refinement_calibration.json','basket_v1.json','basket_calibration.json','sequence_v1.json','frozen_decoder.json','claims_register.csv','cpu_dry_run.txt','basket_cpu_dry_run.json','basket_gpu_probe.json','run_manifest.json']
    page='<!doctype html><meta charset="utf-8"><title>Phase 4 decoder</title><style>body{font:16px system-ui;max-width:1080px;margin:40px auto;padding:0 24px;color:#182b43;background:#f4f6fa}section{background:white;padding:24px;margin:24px 0;border-radius:12px}img{width:100%}.limit{background:#fff0dc;padding:20px;border-radius:10px}a{color:#2356a8}</style><h1>Simulation decoder</h1><p>Phase 4 · Exact soft inventory control · Simulation-trained neural policies</p><p class="limit">Hybrid V1 passes in its tested domain. The scalable actor alone is not validated; small-basket planning accuracy does not establish large-basket accuracy.</p>'+''.join('<section><img src="'+f+'"></section>' for f in figures)+'<section><h2>Evidence</h2><ul>'+''.join('<li><a href="'+f+'">'+html.escape(f)+'</a></li>' for f in links)+'</ul><a href="../../docs/phase4_report.md">Full report and limitations</a></section>'
    (OUT/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':build()

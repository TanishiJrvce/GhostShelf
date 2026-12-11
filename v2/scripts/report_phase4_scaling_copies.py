"""Rebuild copy-only experiment tables from saved numeric results."""
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
import phase4_runtime as rt

OUT=rt.OUT/'projection_distillation/scaling_copies'
RUNS=OUT/'physical_inputs'


def main():
    architecture=json.loads((RUNS/'step1_architecture_inputs.json').read_text())
    inputs=[]
    for head,rows in architecture['inputs'].items():inputs.extend(dict(head=head,**r) for r in rows)
    inputs.extend(dict(head='phi_additive_exact_condition',**r) for r in architecture['conditioning_inputs'])
    with (OUT/'input_scales.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['head','coordinate','min','median','max','std']);writer.writeheader();writer.writerows(inputs)
    levels=[]
    for level in (.005,.01,.02,.05):
        row=json.loads((OUT/f'step0_noise/level_{level:.3f}/summary.json').read_text())
        levels.append(row)
    passing=[r['level'] for r in levels if r['K_RMS_displacement']<=.25]
    target=max(passing) if passing else None
    rt.dump(OUT/'success_target.json',dict(target_TV=target,cutoff_K_RMS_displacement=.25,
        source='Step0 only, before architecture fitting',production_or_selection_numbers_used=False))
    text=['# Copy-only input-scaling and capacity experiments','',
          'No production weights, decoder source, pilot checkpoints or selection settings were changed. No selection worlds are used to choose these experiments. Update0 is used only as the expressly requested initialization/identity reference.','',
          '## Step 0 — accuracy needed for recovery','',
          'Eight named worlds, eight exact-policy histories per world, 156 weeks; full discrete joint K/consumption prior and uniform hidden starting stock. Older source caches have four histories, so these are newly simulated eight-history cohorts using the established exact simulator, seed world+100000.','',
          '| Mean basket TV | K RMS displacement | Signed mean bias | Coverage90 | Meets d≤0.25 |','|---:|---:|---:|---:|:---|']
    for r in levels:text.append(f"| {r['achieved_mean_TV']:.7f} | {r['K_RMS_displacement']:.7f} | {r['signed_bias']:+.7f} | {r['coverage90']:.6f} | {r['passes_recorded_cutoff']} |")
    text+=['',f'**Success target for the following fitting tests: TV {target}.**',
          'This is one fixed seeded Gaussian field, shared across histories and levels; K=0 is unperturbed. Per-world amplitudes are selected using policy TV only, before recovery. TV weights grid candidates and distinct queried physical stock/price states equally. It is not a bound for arbitrary neural error patterns, nor a replacement production recovery gate.',
          'All noisy and free-fit likelihoods marginalize equivalent pack identities. No history path is pruned by probability. The compact terminal calculation was checked against the existing exact hidden-stock filter for all candidates (finite-mask agreement and absolute error ≤1e-9).',
          'Unperturbed free fitting on the new histories is not uniformly exact: world1551934 has d=0.2338056; its d at TV0.005 is0.2736944. This baseline is retained in each per-world report, rather than attributing all displacement to noise.','',
          '## Step 1 — current network','',f"Total trainable parameters: **{architecture['parameter_count']}**.",'']
    for name,layer in architecture['layers'].items():text += [f'### {name}','', '```text',layer,'```','']
    text+=['All coordinate statistics (minimum, median, maximum, population SD) are in `results/p4/projection_distillation/scaling_copies/input_scales.csv` and `results/p4/projection_distillation/scaling_copies/physical_inputs/step1_architecture_inputs.json`. The additive exact-condition coordinates are reported separately.','',
          '## Step 2 — fixed physical units','',
          'Bounds come from the small-world design: K0–4, sigma0.05–0.3, product money0.8–1.2, capacity2–4, usage0.5–2, and the complete menu generator. Context sigma is sigma/product-money. No observed input statistics set a scale or clamp.',
          'The head cover support includes infeasible menu-event queries: (stock_max+quantity_max)/usage_min=16 (feasible baskets ≤8). Scalar cover transforms retain their original meaning. Scale units are powers of two; first-layer columns are multiplied by the same units to preserve the initial function. Bounds include a fixed FP32 endpoint-rounding allowance.',
          'Combined learned trunk plus linear conditioning residual has no fixed finite design range. Latent coordinates retain unit scale and are not physically clamped. An initial implementation incorrectly clamped these learned features to[-1,1]; those runs were stopped, preserved and excluded from every choice (`INVALID_LATENT_CLAMP.json`). Corrected experiments live under `physical_inputs/`. Exact-condition waiting times are not capped at stock depletion: their conservative log-time bound follows the soft Bellman cost span; their scale unit4 follows log1p(maximum physical depletion horizon).',
          '2a folds units into existing first-layer weights. 2b uses the same scaling and resets both heads. Both keep the shared trunk and exact-conditioning architecture. Objective: exact-policy KL only; full64-state batch; fresh Adam beta(.9,.999), eps1e-8; learning rates0.001/0.003; 2000 steps; no clipping.',
          'Step3 is authorized only after all four Step2 final results miss the fixed target: keep the better scaling initialization, replace G/phi tanh with SiLU. Step4 is authorized only if both Step3 final results miss: double width, quadruple width, or add one hidden layer to each head. Width changes keep the existing blocks and zero new output connections; the extra-depth linear layer starts as the identity before its additional SiLU. Shared trunk width remains64.',
          'Initialization scheme and architecture choices use final2000 training-state exact TV only. All pre-specified snapshots are reported. Held-out worlds are not used for choosing a variant. SiLU tail fractions mean preactivation magnitude>6, not a vanishing-gradient guarantee on its positive side.','',
          '## Copy fitting measurements (steps2–4)','',
          '| Variant | LR | Step | Exact TV | Free TV | G RMSE | phi RMSE | G weighted RMSE | phi weighted RMSE |','|:---|---:|---:|---:|---:|---:|---:|---:|---:|']
    all_rows=[]
    for path in sorted(RUNS.glob('*/metrics_*.json')):
        config=path.parent/'configuration.json'
        if not config.exists():continue
        c=json.loads(config.read_text());r=json.loads(path.read_text());all_rows.append(dict(run=path.parent.name,**c,**r))
        text.append(f"| {c['variant']} | {c['lr']:.3g} | {r['step']} | {r['mean_TV_network_exact']:.7f} | {r['mean_TV_network_free']:.7f} | {r['G_RMSE_sigma']:.5f} | {r['phi_RMSE_sigma']:.5f} | {r['G_exact_probability_weighted_RMSE_sigma']:.5f} | {r['phi_exact_probability_weighted_RMSE_sigma']:.5f} |")
    text+=['','Native probability-mass residuals and hidden saturation are retained in every metric JSON. TV diagnostics normalize enumerated native logits, as in the prior accepted sweep; they do not alter the production normalizer. All intermediate and final saved checkpoints remain copies.']
    completed=[]
    for path in sorted(RUNS.glob('*/result.json')):
        r=json.loads(path.read_text());last=r['metrics'][-1];c=r['configuration']
        completed.append(dict(run=path.parent.name,variant=c['variant'],lr=c['lr'],parameters=last['parameter_count'],seconds=r['seconds'],median_update_seconds=r['median_update_seconds'],TV=last['mean_TV_network_exact']))
    text+=['','## Completed run costs','','Wall clock includes interruptions during the capacity track; median update time is reported separately. The tool connection failed twice. Windows Kernel-Power events506/507 separately confirm Modern Standby from01:31:47 (Idle Timeout) to06:08:31 (Input Keyboard) on11December2026, affecting deep_lr3e-03. Training resumed in the same process and completed2000 updates; none of these pauses restarted training. See `interruption.json`.','',
        '| Run | Parameters | Wall seconds | Median update seconds | Final exact TV |','|:---|---:|---:|---:|---:|']
    for r in completed:text.append(f"| {r['run']} | {r['parameters']} | {r['seconds']:.2f} | {r['median_update_seconds']:.5f} | {r['TV']:.7f} |")
    if (RUNS/'step3_edges.json').exists():
        edge=json.loads((RUNS/'step3_edges.json').read_text())
        text+=['','## SiLU edge stress test','',edge['scope'],'','| Model | Beyond physical box | max abs G | max abs phi |','|:---|---:|---:|---:|']
        for model in edge['rows']:
            for row in model['outputs']:text.append(f"| {model['model']} | {row['beyond_fraction']:.0%} | {row['max_abs_G']:.6f} | {row['max_abs_phi']:.6f} |")
    text+=['','## Required before any production change','',
        'A fixed64-state fit is a capacity test, not a recovery pass. A passing change must first train on the accepted32-world pool and meet the same TV target on the eight excluded worlds; otherwise it is memorization. The size and full-batch cost of that larger run must be measured before launch.',
        'Before a production run: verify warm-start/checkpoint loading; full-menu normalizer against enumerated2/3-product probabilities (including tied runouts); K=0 independent identity; same-quantity pack cash odds; money/sigma scaling; finite and precision-consistent gradients; CPU/GPU history-filter and likelihood precision; memory/runtime at intended batch and basket sizes.',
        'Then restore and validate the full-history posterior-KL/policy/matched-pair training path with its fixed data separation and optimizer/RNG saves. Recheck K-response diagnostics against the exact reference, two-product no-regression, excluded-world recovery and canary, the unchanged32-world selection, untouched final recovery, SequenceV1, and explicit large-basket extrapolation limitations. Existing primary coverage/MSE criteria are unchanged. No decoder is frozen by this copy experiment.',
        'Measure old/new3-product basket-evaluation latency with identical menus/stock/precision, then project Phase5 decoder-call cost. A constant-factor timing at3 products does not establish accuracy or runtime at44–96 products.']
    if len(completed)==12:
        passing=sorted([r for r in completed if r['TV']<=target],key=lambda r:(r['parameters'],r['TV']))
        best=min(completed,key=lambda r:r['TV'])
        snapshots=min(all_rows,key=lambda r:r['mean_TV_network_exact'])
        completion=dict(status='COMPLETE',copy_tests=12,steps_each=2000,target_TV=target,
            best_final=best,best_reported_snapshot=dict(run=snapshots['run'],step=snapshots['step'],TV=snapshots['mean_TV_network_exact']),
            qualifying_final_runs=passing,smallest_qualifying_change=passing[0] if passing else None,
            decision_basis='Final2000 exact TV on64 training states, then smallest parameter count; all snapshots reported',
            full_pool_training_started=False,heldout_state_TV_evaluated=False,
            production_changed=False,selection_worlds_used_for_choice=False)
        rt.dump(OUT/'completion.json',completion)
        conclusion=['## Result','',f"All12 prescribed copy experiments are complete. Noise-calibrated target: TV{target}. Best final: **{best['TV']:.7f}**, {best['run']}.",'']
        if passing:
            conclusion += [f"Smallest qualifying copy: {passing[0]['run']} ({passing[0]['parameters']} parameters). Full accepted-pool training and excluded-world generalization remain pending its measured resource check.",'']
        else:
            conclusion += ['**No tested change met the target.** The conditional32-world full-pool training, held-out state evaluation and passing-model latency comparison were not triggered. No production decoder was adopted. This establishes failure under the specified2000-step settings, not a mathematical inability to fit these states.','']
        text[2:2]=conclusion
    csv_rows=[]
    for r in all_rows:
        row={k:r[k] for k in ('run','variant','lr','step','parameter_count','mean_TV_network_exact','mean_TV_network_free','G_RMSE_sigma','phi_RMSE_sigma','G_exact_probability_weighted_RMSE_sigma','phi_exact_probability_weighted_RMSE_sigma','max_native_mass_error')}
        row['hidden_threshold_fractions']=json.dumps(r['hidden_saturation'],sort_keys=True)
        csv_rows.append(row)
    if csv_rows:
        with (OUT/'fitting_metrics.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
    rt.dump(OUT/'tables.json',dict(target_TV=target,noise=[{k:r[k] for k in ('level','K_RMS_displacement','signed_bias','coverage90','achieved_mean_TV')} for r in levels],runs=all_rows))
    sys.path.insert(0,str(rt.ROOT/'.deps-plot'))
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'plot_cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.6))
    axes[0].plot([r['achieved_mean_TV'] for r in levels],[r['K_RMS_displacement'] for r in levels],marker='o')
    axes[0].axhline(.25,color='firebrick',linestyle='--',label='Recorded displacement cutoff')
    axes[0].set(xlabel='Mean exact-policy TV',ylabel='K RMS displacement from exact',title='Gaussian-potential calibration');axes[0].legend(fontsize=8)
    for run in sorted(set(r['run'] for r in all_rows)):
        series=sorted([r for r in all_rows if r['run']==run],key=lambda r:r['step'])
        axes[1].plot([r['step'] for r in series],[r['mean_TV_network_exact'] for r in series],marker='.',label=run)
    axes[1].axhline(target,color='firebrick',linestyle='--',label='Step0 target')
    axes[1].set(xlabel='Copy-only optimizer update',ylabel='Mean exact-policy TV',title='Same64 training states')
    axes[1].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'noise_and_fitting.svg');fig.savefig(OUT/'noise_and_fitting.png',dpi=140);plt.close(fig)
    path=rt.ROOT/'docs/phase4_scaling_copies.md';path.write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(report=str(path),target_TV=target,metric_rows=len(all_rows))),flush=True)


if __name__=='__main__':main()

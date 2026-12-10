"""Assemble the four owner-requested mechanical checks; adopt no fix."""
import csv
import hashlib
import json
import numpy as np
import torch
import phase4_runtime as rt
from phase4_distillation_mechanics import OUT,load


def main():
    read=lambda name:json.loads((OUT/name).read_text())
    audit=read('parameter_audit.json');grad=read('gradient_groups.json')
    ranges={s:read(f'output_ranges_{s:06d}.json') for s in (0,100)}
    coordinate=read('coordinate_check.json');overfit=read('overfit_copy/results.json')
    if grad['status']!='COMPLETE' or len(grad['rows'])!=10 or overfit['status']!='COMPLETE':
        raise RuntimeError('Requested checks are incomplete')
    _,production=load(100)
    unchanged={n:hashlib.sha256((rt.ROOT/'scripts'/n).read_bytes()).hexdigest()==value for n,value in production['source'].items()}
    if not all(unchanged.values()):raise RuntimeError('Production source changed during diagnostics')
    rt.dump(OUT/'summary.json',dict(status='COMPLETE',parameter_audit=audit,gradient_group_summary=grad['summary'],
        output_ranges={str(s):{k:v for k,v in r.items() if k!='per_state_envelopes'} for s,r in ranges.items()},
        coordinate={k:v for k,v in coordinate.items() if k!='rows'},
        overfit=[{k:v for k,v in r.items() if k!='rows'} for r in overfit['results']],
        production_sources_unchanged=unchanged,fix_adopted=False))
    table=[]
    for row in grad['rows']:
        for group,values in row['groups'].items():table.append(dict(update=row['step'],preupdate_checkpoint=row['preupdate_checkpoint'],group=group,**values))
    with (OUT/'gradient_groups_10_updates.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    text=['# Mechanical diagnostics of the stopped distillation pilot','',
        'Four checks requested by the owner. Saved production checkpoints, decoder, objective and optimizer are unchanged. Only the separately authorized64-state copy is trained. No candidate is promoted, no recovery gate is changed, and no fix is adopted.','',
        '## 1. Gradient routing, parameter movement and optimizer','',
        'Ten three-product updates were chosen evenly across the48 such updates, before group measurements: '+', '.join(str(r['step']) for r in grad['rows'])+'. Each uses the actual PRE-update weights, recorded batches/RNG and the previous validated Adam-moment reconstruction. Policy+pair and weighted supervised gradients are recomputed on CPU; posterior is total reconstructed pre-clip gradient minus those components. No selected update has the scheduled monotonicity term.','',
        '| Group | Median supervised norm | Median policy+pair norm | Median posterior norm | Absolute parameter change0→100 | Relative change |',
        '|---|---:|---:|---:|---:|---:|']
    for name,s in grad['summary'].items():
        change=audit['groups'][name]
        text.append(f'| {name} | {s["weighted_supervised"]["median"]:.7f} | {s["policy_plus_pair"]["median"]:.7f} | {s["posterior"]["median"]:.7f} | {change["absolute_change_norm"]:.7f} | {100*change["relative_change_norm"]:.5f}% |')
    text += ['',
        'Shared trunk=menu/item/pool; conditioning inputs=condition_item/condition_pool/phi_condition; G=head; phi=phi. The complete per-update group norms, including unweighted supervised norms, are in gradient_groups_10_updates.csv and gradient_groups.json. Moment-inversion roundoff bounds are retained; these are reconstructed gradients, not logs that were originally recorded.','',
        'One actual Adam parameter group covers all29 parameters. LR=1e-4 in every checkpoint0–100; betas=(0.9,0.999), eps=1e-8, weight decay0. No scheduler is constructed in the matching trainer source or saved in any checkpoint. No model parameter has requires_grad=False and none is omitted from the optimizer. Flags are checked against the identical model definition and matching no-freeze trainer code, because state_dict itself does not serialize requires_grad. Only head.2.bias is exactly unchanged; it cancels in the G(m)-G(0) anchor and is not evidence of a frozen G head.','',
        '## 2. Saturation and output ranges','',
        'Phi: gate*Linear(Tanh(Linear(Tanh(Linear(x)+phi_condition(exact_inputs))))). There is NO final output activation, clamp or permanent finite output bound. G: gate*(Linear(Tanh(Linear(features,cover_features(m)))) minus that same head evaluated at m=0). Gate=(K/sigma)/(1+K/sigma). Both are energy potentials in sigma units; there is no extra money or1/(1-beta) scale. G uses float64 head layers; phi uses FP32 layers then converts the energy to float64.','',
        'There are no scalar-output bounds to hit. Hidden tanh saturation is therefore reported separately. The descriptive near-bound criterion is|tanh(z)|>=0.99, not a scientific gate. All percentages below use only relevant product/category evaluations on990 accepted fixed training states, excluding dummy product-cover outputs.','',
        '| Update | phi hidden1 near-bound | phi hidden2 near-bound | G hidden near-bound | Exact numerical tanh-bound shares |',
        '|---|---:|---:|---:|---:|']
    for step,r in ranges.items():
        d=r['activation_distributions'];names=('phi_tanh1_output','phi_tanh3_output','G_tanh_output_at_m')
        text.append(f'| {step} | {100*d[names[0]]["abs_ge_099_fraction"]:.5f}% | {100*d[names[1]]["abs_ge_099_fraction"]:.5f}% | {100*d[names[2]]["abs_ge_099_fraction"]:.5f}% | '+', '.join(f'{100*d[n]["exact_numeric_bound_fraction"]:.5f}%' for n in names)+' |')
    text += ['', 'Output linear values BEFORE the gate (there is no subsequent scalar activation):','',
        '| Update / scalar | Min | p01 | p05 | Median | p95 | p99 | Max |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for step,r in ranges.items():
        for label,key in [('phi','phi_final_linear_before_gate'),('G at m','G_final_linear_at_m')]:
            d=r['activation_distributions'][key]
            text.append(f'| {step}/{label} | '+' | '.join(f'{d[k]:.6f}' for k in ('minimum','p01','p05','median','p95','p99','maximum'))+' |')
    text += ['', 'Hidden pre-tanh distributions and gated coupling values are fully retained in output_ranges_*.json. Target distributions in the SAME canonical gauge as the supervised loss:','',
        '| Target | Min | p01 | p05 | Median | p95 | p99 | Max |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,key in [('phi','phi_target_distribution'),('G','G_target_distribution')]:
        d=ranges[0][key]
        text.append(f'| {label} | '+' | '.join(f'{d[k]:.6f}' for k in ('minimum','p01','p05','median','p95','p99','maximum'))+' |')
    text += ['',
        'With trainable final linear weights, the architecture-wide output range is unbounded:0% of finite targets are outside a permanent architectural output range. K0 coupling/targets are identically zero. Current fixed weights nevertheless impose conservative canonical envelopes: |phi-centred|<=2*gate*||w_phi||1; |Gcanonical|<=2*gate*(||w_G||1+3||w_phi||1), including the phi mean shifts absorbed into G. The target shares outside these current-weight envelopes are:','',
        '| Update | phi outside current-weight envelope | G outside current-weight envelope |','|---|---:|---:|']
    for step,r in ranges.items():text.append(f'| {step} | {100*r["phi_target_outside_current_weight_envelope_fraction"]:.5f}% | {100*r["G_target_outside_current_weight_envelope_fraction"]:.5f}% |')
    text += ['', 'These are not hard output clamps or permanent capacity claims: weights may grow. A target inside the envelope is not guaranteed attainable for its particular input.','',
        '## 3. Stored oracle potentials through the trainer decoder','',
        'Fifty accepted training states(25 tied/25 untied) from the fixed64-state diagnostic set are used. Only the coupling/phi output methods of a diagnostic actor are replaced by table lookups. The inherited RunoutProductPolicy.distribution and log_prob are unchanged and called through phase4_history_batches.log_probabilities, the actual policy-loss batch path. The original supervised loss is also called directly. This is not a separate reconstruction of decoder probabilities.','',
        f'- Mean injected/exact TV: **{coordinate["mean_TV_injected_exact"]:.12f}**.',
        f'- Mean stored free/exact TV on these SAME states: **{coordinate["mean_TV_free_exact"]:.12f}**.',
        f'- Maximum injected/free TV: **{coordinate["max_TV_injected_free"]:.6g}**.',
        f'- Maximum supervised oracle loss: **{coordinate["max_supervised_loss"]:.6g}**.',
        f'- Maximum native probability mass residual: **{coordinate["max_raw_mass_error"]:.6g}**.','',
        'The0.002731 mean is higher than the previously quoted~0.0006 full-sample average because this is a different50-state sample; injection matches its actual per-state reference rather than forcing the earlier average. All per-state comparisons are retained. Both sides use phi centring per minimum/product, its shifts absorbed into G, G(largest feasible minimum)=0, sigma-unit energies, identical physical m and product indices. Network outputs are already gated before comparison; oracle labels are realized energies and are not gated again. Unreachable internal witness/action queries receive finite placeholders but never alter a feasible basket; all feasible indices are checked.','',
        '## 4. Supervised-only overfit on a copy','',
        'Fresh copy of saved update0;64 fixed accepted training states(32 tied/32 untied), same original supervised loss and its fixed global coefficient0.012883068269834128, fresh normal Adam at1e-4 with the same betas/epsilon. No other losses, gradient clipping, architecture change, data refresh or learning-rate change. Full64-state batches for300 steps on CPU after the timed three-step CPU dry run. Copy checkpoints remain separate and are not promoted. TV uses enumerated normalized energies only as a diagnostic and records the native mass residual.','',
        '| Copy step | G RMSE sigma | phi RMSE sigma | Mean network/free TV |','|---|---:|---:|---:|']
    for r in overfit['results']:text.append(f'| {r["step"]} | {r["G_RMSE_sigma"]:.6f} | {r["phi_RMSE_sigma"]:.6f} | {r["mean_TV_network_free"]:.6f} |')
    text += ['',
        '## What these results support — no fix adopted','',
        'No-gradient-to-phi is not supported: supervised gradients reach that head and conditioning layers. Frozen or omitted parameters are ruled out by optimizer/source audit and nonzero parameter movement. Coordinate mismatch is ruled out by the direct trainer-path insertion and near-zero oracle loss. Phi tanh saturation is not supported: neither hidden phi layer is near0.99 on the measured states, and its scalar output is not clamped. G hidden saturation is present(47.19% at0;50.71% at100), so G responsiveness/optimization is a plausible contributor, not an established sole cause.','',
        'The supervised-only copy does NOT fit easily after300 normal-optimizer steps: G remains8.743 sigma RMSE, phi3.417, and mean TV0.222. Therefore the conditional premise for concluding posterior imbalance alone is NOT met. Previously measured posterior dominance still exists, but a fitting/optimization limitation in the existing G/phi parameterization under this setup persists without posterior loss. This test is not a proof of a mathematical representation limit;300 steps at the fixed normal learning rate do not establish that.','',
        'No production fix, objective change, architecture redesign, additional training run or threshold revision is made. All diagnostic measurements and the isolated copy are preserved for the owner to decide the next action.', '']
    (OUT/'report.md').write_text('\n'.join(text),encoding='utf-8')
    print(json.dumps(dict(status='COMPLETE',gradient_summary=grad['summary'],coordinate_mean_TV=coordinate['mean_TV_injected_exact'],overfit=[{k:v for k,v in r.items() if k!='rows'} for r in overfit['results']]),indent=2),flush=True)


if __name__=='__main__':main()

"""Interpret saved cross-phase audit evidence without rebuilding any phase."""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/audit_p0_p4'


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def main():
    integrity = read('results/audit_p0_p4/integrity.json')
    ledger = read('results/audit_p0_p4/lineage_and_accounting.json')
    menus = read('results/audit_p0_p4/market_simulator_contracts.json')
    packs = read('results/audit_p0_p4/three_pack_contract.json')
    parity = read('results/audit_p0_p4/cpu_gpu_numeric_parity.json')
    baseline = read('results/p4/joint_value/baseline_contract_cpu.json')
    bad_baseline = read('results/p4/joint_value/zero_K_dataset_probe.json')
    repair = read('results/p4/joint_value/critic_validation.json')
    original = read('results/p4/basket_v1.json')
    mechanisms = read('results/p4/diagnostics/mechanisms.json')
    test_reports = [read('results/audit_p0_p4/tests/' + name) for name in
                    ('phase0_3_tests.json', 'phase4_tests.json')]
    if ledger['status'] != 'COMPLETE' or any(r['status'] != 'PASS' for r in test_reports):
        raise RuntimeError('The requested audit evidence is incomplete or has failed tests.')
    if not all(r['checksum_matches'] and r['original_inventory_agrees'] for r in integrity['raw_files']):
        raise RuntimeError('Raw integrity checks failed; do not describe this as unchanged data.')
    if any(p['changed_code'] or p['missing_code'] or p['changed_input_metadata'] for p in integrity['phases']):
        raise RuntimeError('A preserved phase no longer matches its saved provenance.')
    if not integrity['frozen_menu_checksum_matches'] or not all(
            integrity['original_decoder'][k] for k in ('weights_match', 'implementation_matches')):
        raise RuntimeError('Frozen artifact integrity checks failed.')
    for row in ledger['markets']:
        if any(row[k] for k in ('invalid_purchase', 'invalid_quantity', 'changed_line_id',
                               'missing_p2_links', 'extra_p2_links')):
            raise RuntimeError('Unresolved ledger/link failures: ' + row['market'])
        if not all(r['exact_source_row_coverage'] for r in row['lineage']):
            raise RuntimeError('Source row accounting failed: ' + row['market'])
        if row['p2_links']['n'] != row['purchases'] or row['p2_links']['unique_line_ids'] != row['purchases']:
            raise RuntimeError('Entity links do not preserve ledger lines: ' + row['market'])
        if row['cycles']['source_lines'] != row['purchases'] or row['cycles']['nonpositive_next_gaps']:
            raise RuntimeError('Cycle accounting failed: ' + row['market'])

    findings = [
        dict(id='F1', finding='Action-probability validation was used as a continuation-value contract',
             causal_scope='Confirmed impossible zero-K targets in the initial joint-value repair; not a complete explanation of original positive-K actor failure',
             state='Corrected in isolated repair; preserved decoder is unchanged',
             evidence=['results/p4/joint_value/zero_K_dataset_probe.json', 'results/p4/joint_value/baseline_contract_cpu.json'],
             source=['scripts/phase4_single.py:surrogate_policy', 'scripts/phase4_worlds.py:world', 'scripts/phase4_value_worlds.py:consistent_values']),
        dict(id='F2', finding='The reusable actor underfits shared-trip continuation effects',
             causal_scope='Confirmed on training worlds and controlled K ablations; the remaining shared-critic fitting mechanism is not fully isolated',
             state='Unresolved; latest shared critic fails',
             evidence=['results/p4/diagnostics/root_cause.json', 'results/p4/diagnostics/mechanisms.json', 'results/p4/joint_value/critic_validation.json'],
             source=['scripts/phase4_basket.py:TripPolicy', 'scripts/phase4_basket.py:BasketValue', 'scripts/phase4_train_basket.py:train']),
        dict(id='F3', finding='Per-world CPU accuracy fits did not validate shared-model learning',
             causal_scope='Confirmed mismatch with the owner\'s representative CPU-run instruction',
             state='Unresolved; shared multi-world CPU accuracy run required before scaling again',
             evidence=['results/p4/joint_value/cpu_control.json'],
             source=['scripts/run_phase4_joint_value.py:main', 'scripts/phase4_train_joint_value.py:require_cpu', 'scripts/phase4_train_joint_value.py:preflight']),
        dict(id='F4', finding='Planner-assisted V1 pass is not completion of the learned whole-trip actor',
             causal_scope='Confirmed reporting/gate scope problem; does not generate the numerical error',
             state='Overall Phase 4 explicitly incomplete; historical limited hybrid retained',
             evidence=['results/p4/basket_v1.json', 'results/p4/run_manifest.json', 'results/p4/diagnostics/mechanisms.json'],
             source=['scripts/phase4_train_basket.py:train', 'scripts/run_phase4.py']),
        dict(id='F5', finding='Phase 4 neural menu schema cannot represent all resolved Phase 2 menu shapes',
             causal_scope='Confirmed future integration defect; no current real-data decoder fit or observed market truncation',
             state='Unresolved; multiple breaks and variable pack counts need a faithful interface',
             evidence=['results/audit_p0_p4/market_simulator_contracts.json', 'results/audit_p0_p4/three_pack_contract.json'],
             source=['scripts/phase4_scenarios.py:context', 'scripts/phase4_scenarios.py:pad_single', 'scripts/phase4_single.py:economics']),
        dict(id='F6', finding='Learned action residual can change known price odds for equivalent physical baskets',
             causal_scope='Confirmed original actor defect; controlled projection barely improves total error',
             state='Preserved actor unchanged; isolated repair constrains continuation corrections to physical successors',
             evidence=['results/p4/diagnostics/mechanisms.json', 'results/audit_p0_p4/tests/phase4_tests.json'],
             source=['scripts/phase4_basket.py:TripPolicy.distribution', 'scripts/phase4_value_actor.py']),
    ]
    purchase_count = sum(r['purchases'] for r in ledger['markets'])
    aside_count = sum(r['set_aside'] for r in ledger['markets'])
    streams = sum(len(r['lineage']) for r in ledger['markets'])
    tests = sum(job['tests'] for report in test_reports for job in report['jobs'])
    multi_tier = sum(r['multiple_break_schedules'] for r in menus['menu_complexity']
                     if r['market'] == 'online_retail_ii' and r['model'] != 'unresolved')
    three_pack = sum(r['more_than_two_pack_schedules'] for r in menus['menu_complexity']
                     if r['market'] == 'amazon' and r['model'] == 'pack')
    raw = original['raw_actor']['by_products']
    repaired = repair['by_products']
    worst_baseline = max((w for r in bad_baseline['records'] for w in r['worst']), key=lambda r: r['value_rms'])
    max_baseline_mse = max(r['max_normalized_value_mse'] for r in baseline['groups'])
    max_parity_tv = max(r['mean_probability_tv'] for r in parity['records'])
    table = '\n'.join(f"| {r['market']} | {r['purchases']:,} | {r['set_aside']:,} | {r['p2_links']['n']:,} |" for r in ledger['markets'])
    ablation = '\n'.join(f"| {r['products']} | {r['mean_tv']:.6f} | {r['same_world_K_zero_tv']:.3g} | {r['tv_after_equivalent_quantity_cost_projection']:.6f} |" for r in mechanisms['records'])
    doc = f'''# Phase 0–4 root-cause audit

Current assessment: **Phase 4 is incomplete.** The saved small-basket hybrid works in its limited tested domain; the required reusable whole-trip actor has not passed V1. The latest shared-critic repair is also FAILED. No Phase 5 inference has started.

The audit found a real continuation-value contract failure inside Phase 4, an unrepresentative CPU accuracy test, and a separate menu-interface gap. It found no lost source rows or entity-link corruption in the checks across Phases 0–2. Phase 4 training has no numerical dependency on those market ledgers: it generates synthetic worlds and reads Phase 3 only as a readiness gate. The current synthetic fitting error therefore does not originate in market cleaning, menu estimates or the retail placebo.

## Confirmed cascade inside Phase 4

`single-product action probabilities pass → downstream assumes the returned values are accurate → values become the independent-product baseline → the joint correction cannot repair the baseline at K=0`.

`surrogate_policy` performs a fixed number of policy-evaluation/improvement steps. Its final policy is an improvement of the policy whose value it returns. A good final action distribution does not establish that these returned continuation values are accurate. Long-lived stock classes make that distinction consequential. `phase4_worlds.world` then supplies those values to the joint model without checking the stronger value contract.

In the baseline probe, the worst recorded value RMS error was {worst_baseline['value_rms']:.6f} synthetic monetary units even though its action TV was {worst_baseline['policy_tv']:.6f}. The repair represents joint value as an independent baseline plus K times a joint correction. At K=0 the trainable correction vanishes: an incorrect baseline creates a target the network cannot fit, regardless of training time. These are stock-dependent errors after anchoring, not harmless common value offsets. [Probe](../results/p4/joint_value/zero_K_dataset_probe.json).

The isolated repair now converges independent-product policy evaluation before consuming its values, checks convergence explicitly and retains float64 values. On {sum(r['worlds'] for r in baseline['groups'])} zero-K worlds, maximum normalized value MSE is {max_baseline_mse:.3g}. This fixes that contract. It does **not** fix the full basket model. Exact independent values barely change the difficult positive-K examples in the earlier controlled ablations. The baseline defect must not be presented as the sole cause. [Corrected contract](../results/p4/joint_value/baseline_contract_cpu.json), [earlier ablations](../results/p4/diagnostics/root_cause.json).

## Why the basket model still fails

A shared trip cost changes the future value of all inventory jointly. A purchase can bring another product onto a visit that was already worthwhile and change the date of the next visit. Correctly charging K for today's nonempty basket does not supply this future coordination value.

The original actor starts with independent continuation values and learns per-product score corrections plus a trip correction. Its `BasketValue` class is not trained or used by the actor trainer. This is not proof that direct policy learning cannot work; it explains where the entire burden was placed. Controlled experiments localize the large error to learning shared-K behavior, including on training worlds:

| Products in difficult world | Raw actor TV | Same world, K=0 TV | Enforce equivalent-basket price identity |
|---|---:|---:|---:|
{ablation}

These are selected diagnostic worlds, not population averages. Correcting trip/no-trip odds alone also leaves large errors; basket contents and quantities are wrong too. Free state-specific mixtures can fit the tested difficult states closely, so a gross four-plan ceiling is not established. Global feature expressiveness and optimization remain possible contributors. [Controlled diagnosis](../results/p4/diagnostics/root_cause.json), [mechanisms](../results/p4/diagnostics/mechanisms.json).

The latest shared-critic repair fails even after independent-baseline correction:

| Model/evaluation | Two-product mean TV | Three-product mean TV |
|---|---:|---:|
| Original raw actor | {raw['2']['mean_tv']:.6f} | {raw['3']['mean_tv']:.6f} |
| Shared-critic repair | {repaired['2']['mean_tv']:.6f} | {repaired['3']['mean_tv']:.6f} |
| Mean-TV gate | {repair['gate']['mean_tv']:.2f} | {repair['gate']['mean_tv']:.2f} |

The repair rows measure a policy induced directly by the learned critic, before training the new compressed actor; the two rows are different model stages and test sets, not a controlled improvement comparison. Each repair group has {repaired['2']['settings']} held-out settings. Its setting-p95 errors are {repaired['2']['percentile95_tv']:.6f} and {repaired['3']['percentile95_tv']:.6f}, against {repair['gate']['percentile95_tv']:.2f}. The new actor trainer has not run because its critic prerequisite fails. [Failed repair](../results/p4/joint_value/critic_validation.json).

Discounting at beta=0.999 gives a long horizon. Discrete quantities and deterministic usage can preserve inventory phases for a long time; small probability errors in rare phase-changing actions can change future costs substantially. A small Bellman residual or average value loss is therefore insufficient evidence of action accuracy. This is a conditioning mechanism found in CPU experiments, not evidence that the economic model must change.

The remaining shared-network fitting bottleneck is localized but **not fully explained by one proven optimizer or representation defect**. Claims that a longer run, another feature, or the corrected baseline alone will solve it would go beyond the evidence. Forecast features were added in critic version 3 but have not passed a shared learning test or broad training.

## Build instructions that were not met

The CPU `cpu_control` loop instantiates a new `JointValue` inside each world iteration. Those successful fits show that separate networks can learn separate tiny problems. GPU training instead fits one network across buyers, menu types and basket sizes. Its preflight takes only a few updates on one world and checks execution, gradients, runtime and memory. It does not demonstrate learning the intended shared mapping.

Treating the separate-world fits as the representative accuracy dry run did not meet the owner's instruction. I should have caught this before scaling. A shared multi-world CPU learning fixture using the actual training path must establish training fit before another substantial run. A finite-gradient smoke test cannot stand in for it. [CPU runner](../scripts/run_phase4_joint_value.py), [GPU prerequisite and preflight](../scripts/phase4_train_joint_value.py), [owner's rule](working_principles.md#9-owner-clarification-first-principles-design-and-cpu-dry-runs).

The earlier hybrid passes by running small-basket joint planning to convergence, and the diagnostics reproduce that answer without the learned actor. That validates the planner, not the reusable policy required by Task 25. The old `PASS_VALIDATED_DOMAIN` manifest explicitly discloses failed scalable accuracy, but it must not be used as overall Phase 4 completion. The saved actor header's `v1_passed=True` refers to its planner-assisted configuration and is too ambiguous for raw-actor promotion. Historical artifacts are preserved; current build status now states INCOMPLETE.

The original action residual also permits learned changes to the known cash-price odds of pack compositions with identical physical successors. Its controlled correction barely improves the difficult worlds, so this is a separate structural defect rather than the main explanation. The isolated new actor parameterization preserves that identity; it still requires successful shared training and raw V1.

## Phases 0–3: integrity, lineage and qualifications

All {len(integrity['raw_files'])} raw-file checksums match both the checksum manifest and the original inventory. Recorded production source hashes and input metadata match for Phases 0–4. The frozen menu hash and original decoder implementation/weight hashes also match. [Integrity evidence](../results/audit_p0_p4/integrity.json).

Every source row in {streams} transaction streams appears exactly once in the union of retained and set-aside rows, with contiguous source-row coverage. The totals are {purchase_count + aside_count:,} source rows, {purchase_count:,} retained purchase lines and {aside_count:,} explicitly set aside. Set-aside records include documented repeats, returns and unusable lines; full source-row coverage is not a claim that economic duplicates should remain purchases.

| Market | Retained purchases | Set aside | Phase 2 unique line links |
|---|---:|---:|---:|
{table}

Bidirectional ledger/entity joins find no missing or extra links. Cycle source-line totals reconcile, and no next-order gaps are nonpositive. Audited Amazon family/product and survey/buyer keys are unique, so those joins do not fan out. [Lineage and accounting](../results/audit_p0_p4/lineage_and_accounting.json).

Apparent discrepancies were reconciled rather than suppressed: Amazon listing counts become documented physical family units and match the cycle totals exactly; Austin zero quantity/price pairs with positive amounts remain purchases with missing physical units and flags. The Austin relative-money exceptions are all within half a cent. Unknown buyers remain explicit. Posted-price fields were not filled with paid prices. These facts do not establish that every institutional interpretation is proven; Phase 0's documented unconfirmed facts remain qualified. [Contract accounting](../results/audit_p0_p4/market_simulator_contracts.json).

Phase 1 is descriptive and supplies no numerical training inputs to the decoder. Phase 2 preserves its unresolved-menu flags. Phase 3's corrected identified placebo families do not reject zero, but the all-unit retail placebo is unidentified and causal-use flags remain false. Full menu/encoder estimation uncertainty has not been propagated. A Phase 3 PASS applies to those stated tests and is not blanket causal identification. None of these qualifications numerically cause the synthetic Phase 4 fitting error. [Phase 3 report](phase3_report.md), [training dependency graph](../results/audit_p0_p4/training_dependency_graph.json).

## Real menu coverage gap that would matter downstream

The frozen Phase 2 output contains {multi_tier} resolved retail schedules with multiple breaks and {three_pack} resolved Amazon schedules with more than two pack options. The Phase 4 neural context has one break and two pack columns. The exact reference supports three-pack actions, but a reproduced three-pack case has the same neural context as its two-pack counterpart and fails neural batch construction: `{packs['batch_exception']}`.

There is no market-to-simulator adapter or current real-data fit, so this reproduces an unsupported interface, not observed deletion of market records. Full menu schedules must be represented faithfully before real-market inference; dropping extra breaks or packs would change buyer incentives and violate the project instructions. [Menu inventory](../results/audit_p0_p4/market_simulator_contracts.json), [minimal reproduction](../results/audit_p0_p4/three_pack_contract.json).

## Numerical and test evidence

The {tests} existing Phase 0–4 fixture tests pass, including the new joint-value tests. These check specific properties, not shared-model learnability or complete research validity. Saved-model CPU/GPU parity has maximum mean policy TV {max_parity_tv:.3g} across the tested examples, far below the failed model errors. Gradients also agree closely. This comparison used no optimizer steps or parameter updates. Hardware precision is not supported as the explanation in these examples. [Test records](../results/audit_p0_p4/tests/phase0_3_tests.json), [Phase 4 tests](../results/audit_p0_p4/tests/phase4_tests.json), [numeric parity](../results/audit_p0_p4/cpu_gpu_numeric_parity.json).

The audit did not rerun every full phase or externally reverify institutional legal facts. It checked current saved artifacts, full transaction lineage, code dependencies, domain fixtures and targeted numerical counterexamples. No raw files, original decoder weights or frozen market schedules were rewritten. Stopped/failed experimental manifests and revisions remain visible; none count as successful validations.

## Required continuation

Keep the agreed architecture, costs, economic noise and V1 gate. First establish a shared multi-world CPU learning run that uses the actual intended training path and measures both action accuracy and runtime/memory. Diagnose any failed training fit there before scaling. Retain the corrected independent-value contract and exact known-cost identities. Represent variable menu breaks and pack options faithfully rather than trimming valid Phase 2 schedules. Then train the shared critic and compressed whole-trip actor, validate raw probabilities and sequences on separate exact worlds, and freeze only the passing raw decoder. Joint planning remains a reference/diagnostic for this gate. Phase 5 remains unstarted.

The current failure is an explicit failed accuracy result, not an unexplained connection error. Reconnecting or repeating the same GPU training cannot correct these build contracts.
'''
    (ROOT / 'docs/phase0_4_root_cause_audit.md').write_text(doc, encoding='utf-8')
    assessed = dict(status='AUDIT_COMPLETE_WITH_CONFIRMED_DEFECTS',
                    assessed_utc=datetime.now(timezone.utc).isoformat(), phase4_complete=False,
                    raw_actor_v1_passed=False, shared_critic_passed=repair['passed'],
                    audit_fixture_tests=tests, findings=findings,
                    report='docs/phase0_4_root_cause_audit.md')
    (OUT / 'findings.json').write_text(json.dumps(assessed, indent=2), encoding='utf-8')
    active = ROOT / 'ACTIVE_BUILD.md'
    backup = OUT / 'ACTIVE_BUILD.before_audit.md'
    if active.exists() and not backup.exists():
        shutil.copyfile(active, backup)
    active.write_text('''# Current continuation

**Phase 4 is incomplete. No training job is active.** The owner requested a root-cause audit across Phases 0–4. See [the audit](docs/phase0_4_root_cause_audit.md) and [findings](results/audit_p0_p4/findings.json).

All raw hashes and preserved production hashes match. Full transaction lineage and Phase 2 entity/cycle accounting reconcile. Existing Phase 0–4 tests pass. No market ledgers numerically enter Phase 4 training; it is synthetic-only.

A real Phase 4 cascade was found: probability-only surrogate validation did not validate the continuation values later treated as an exact independent baseline. The isolated repair now converges independent values and passes the zero-K identity check. This does not explain or repair the main positive-K actor errors. The latest shared critic (`results/p4/joint_value/critic_validation.json`) is FAILED; the new actor trainer has not run. Critic version 3 adds forecast features but has not passed shared learning or broad training. Do not claim that these additions fixed the model.

The saved CPU accuracy fits train separate networks per world. They are not a representative accuracy dry run for one shared network across worlds. Before another substantial/GPU run, establish a shared multi-world CPU learning fixture using the intended path, including runtime/memory and actual action fit. A few finite-gradient updates do not satisfy that requirement.

The Phase 2-to-decoder interface also needs faithful support for multiple menu breaks and variable pack counts. Valid Phase 2 menus exceed the current neural schema. No market-to-simulator adapter or real-market fit exists yet; do not silently trim those menus later.

The original limited hybrid (`results/p4/run_manifest.json`, `frozen_decoder.json`) is preserved with its declared PASS_VALIDATED_DOMAIN scope. Joint planning passes without the learned actor; its pass does not complete the raw whole-trip gate. Original code/weights remain unchanged. Repair work is isolated in `scripts/phase4_joint_value.py`, `phase4_value_worlds.py`, `phase4_value_actor.py`, the joint-value runners, and `results/p4/joint_value`. Failed/revised experiments remain saved.

Phases 0–2 retain their completed artifacts. Phase 3 design version 3 has a qualified PASS: eight identified placebos do not reject zero, two are unavailable, the all-unit retail placebo is unidentified, and causal-use flags remain false. See `docs/phase3_report.md`. This does not supply blanket causal identification.

Architecture and economic sigma stay fixed. GPU use and the isolated CUDA PyTorch installation are authorized, with representative CPU runs first. Raw files and frozen menus stay unchanged. The next build objective is a passing reusable whole-trip decoder, validated against separate exact small-basket worlds without joint planning at prediction, then frozen. Phase 5 has not started and is not authorized.
''', encoding='utf-8')
    sources = sorted(OUT.glob('*.json')) + [ROOT / 'results/p4/joint_value/critic_validation.json',
                                          ROOT / 'docs/phase0_4_root_cause_audit.md']
    (OUT / 'assessment_evidence_hashes.json').write_text(json.dumps(
        {str(p.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sources if p.name != 'assessment_evidence_hashes.json'}, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in assessed.items() if k != 'findings'}, indent=2))


if __name__ == '__main__':
    main()

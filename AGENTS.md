# Project instructions

Read [the owner's working principles](v2/docs/working_principles.md) before project work. They take precedence over the task list. Use the supplied brief in `v2/docs/project_prompt.md` and `v2/docs/agent_tasks.md` for the agreed architecture and outcomes.

Design from first principles and domain understanding before implementing. Run a small representative CPU dry run before substantial runs or any GPU work; check runtime and memory before scaling. Avoid arbitrary restrictions, reactive workarounds, silent failures and unaccounted changes to data. The owner accepts additive novelty and scopes the novelty review to 2020 onward. Do not reopen the agreed model design.

The active fresh Phase 0 entry point is `v2/scripts/run_phase0.py`; its outputs are under `v2/results/p0/restart`, `v2/data/interim/restart`, `v2/data/lines/restart` and `v2/docs/data_cards/restart`. Earlier implementation and results are preserved but are not inputs. Raw data and its checksum manifest remain unchanged. A FAILED/RUNNING manifest is not a successful audit. Do not proceed to later phases when only Phase 0 was requested.

Phase 1 was subsequently requested and is built. Its entry point is `v2/scripts/run_phase1.py`; outputs are under `v2/results/p1`, with findings in `v2/docs/phase1_report.md` and methods in `v2/docs/phase1_methods.md`. The owner asks to prioritize building over additional auditing.

Phase 2 is built with a PASS manifest and passed menu gate. Its fresh entry point is `v2/scripts/run_phase2.py`; outputs are under `v2/data/processed/phase2` and `v2/results/p2`. Use the frozen cost API; unresolved menus remain flagged and must not be silently treated as valid price schedules. The owner authorizes GPU use whenever the validated workload needs it; CPU dry runs still precede substantial/GPU runs.

Phase 3's corrected design version 3 is PASS under `v2/results/p3`, using `v2/scripts/run_phase3.py`. Read `v2/PHASE3_CHECKPOINT.md` and `v2/docs/phase3_report.md`. Retail validation now uses independent buyer folds, fixed quantities within buyer/product pairs and pre-activation placebos with replicated local price support. The all-unit retail placebo is unidentified; the incremental placebo is estimable. All causal-use flags remain false, and longer actual-price horizons remain unavailable. Earlier failed designs are preserved under `results/p3/revisions`.

The owner subsequently authorized Phase 4. The active entry point is `v2/scripts/run_phase4.py`; outputs are under `v2/results/p4`, with synthetic training settings under `v2/data/simulated/phase4`. Read `v2/ACTIVE_BUILD.md` for the latest build state. Training uses simulation only. Freeze only after action-probability and sequence V1 gates pass, and distinguish the accuracy of the neural actor alone from the accuracy of a decoder that uses planning refinements. Flag parameters and basket sizes outside the validated domain. Phase 5 has not been authorized.

# Phase 0 checkpoint — audit completed

The audit was paused for the owner's battery warning, then resumed and completed on 8 December 2026. The current [run manifest](results/p0/restart/run_manifest.json) is **PASS_WITH_DOCUMENTED_UNCONFIRMED_FACTS**. No Phase 0 job remains running. Phase 1 has not started.

## Current evidence

- [Audit report](results/p0/restart/REPORT.md): the entry point to the completed audit and its limitations.
- [Final test log](results/p0/restart/test_results.txt): all tests passed. Representative CPU fixtures passed before the substantial run. No GPU was used.
- [Raw inventory](results/p0/restart/raw_inventory.csv): all supplied files match the checksum baseline; raw files remain unchanged. Saved conversions were revalidated and reused on resume.
- [Cleaning waterfall](results/p0/restart/waterfall.csv) and [reconciliation](results/p0/restart/reconciliation.csv): every raw transaction is accounted for. Non-purchase and problematic records remain traceable.
- [Data cards](docs/data_cards/restart), [source register](docs/phase0_sources.md), [data contract](docs/phase0_data_contract.md), and [active plan](docs/phase0_restart.md).
- [Plan facts](results/p0/restart/plan_facts.csv), [method sensitivity](results/p0/restart/slope_method_sensitivity.csv), and [lead re-verification](results/p0/restart/lead_reverification.csv).
- [Amazon title audit](results/p0/restart/amazon_pack_audit.csv): the fixed draw was explicitly reviewed in this chat; it is AI-assisted, not independent human/product-page validation. Only reviewed families passing the strict semantic rules are eligible.

## Implementation and instructions

The active entry point is `scripts/run_phase0.py`. Use `C:\Users\jtani\miniconda3\python.exe`; the generic `python` command is not on this shell's PATH. DuckDB is installed locally in `.deps` and pinned in `requirements-phase0.txt`.

The code was written from scratch. Earlier implementation/results are preserved but are not inputs. Only the supplied raw files, checksum baseline and project specification govern the audit. Unrelated workspace changes must be preserved. No commit or push was made.

Read root `AGENTS.md` and [the working principles](docs/working_principles.md) before future tasks. Preserve the agreed combined architecture and exactly two RL uses. The owner accepts additive novelty and scopes the novelty review to 2020 onward. Design from domain understanding and first principles; run representative CPU dry runs before substantial/GPU work; check runtime and memory; avoid arbitrary restrictions, silent failures and unaccounted transformations.

The repeat-annotation gap identified before the pause is resolved: retained same-source repeats now carry a count and an explicit candidate flag, tested on CPU examples and the production outputs. Copies across Iowa parts and retail sheets are distinguished from within-source multiplicity. Austin amount-only lines retain recorded zeros alongside normalized missing units. Legacy department segments remain unresolved. Amazon order IDs remain null. Paid-price diagnostics never fill posted-price fields.

## Remaining uncertainty and next scope

The source register marks unresolved historical fees, notice timing, procurement eligibility/implementation dates, licences and download provenance as UNCONFIRMED. They are documented audit limitations, not verified identifying assumptions. The scoped literature review and AI-assisted title audit retain their stated limits.

Phase 0's stated audit gate permits sourced facts or explicit UNCONFIRMED labels; that is the basis for the qualified pass. It is not completion of later economic or model gates. Start Phase 1 only when requested.

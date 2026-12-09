# Phase 0 restart — audit report

Built from scratch from the supplied raw files and checksum manifest. Legacy code and results are not inputs. Raw files remain unchanged. Scope ends at Phase 0.

## Raw inventory and profiles

All 10 supplied files match their baseline SHA-256 checksums. Each CSV member has an independently traceable faithful Parquet copy. CSV fields remain lexical strings; the original retail Parquet retains its source types.

See [raw inventory](raw_inventory.csv), [all field schemas](raw_columns.csv), the per-market `*_fields.csv`, `*_monthly.csv`, and `*_top_values.csv` files. Download dates and any unverified licences are explicitly marked UNCONFIRMED.

## Cleaning and reconciliation

| Market | Raw transaction rows | Purchase lines | Set aside |
|---|---:|---:|---:|
| iowa | 14,421,134 | 12,898,264 | 1,522,870 |
| austin | 68,546 | 68,546 | 0 |
| online_retail_ii | 1,067,371 | 1,015,148 | 52,223 |
| amazon | 1,850,717 | 1,849,744 | 973 |

Every transaction is in exactly one ledger partition. Returns, cancellations, nonmerchandise, invalid/nonpositive values and source-copy artifacts are retained separately with lineage. Amount-only Austin records remain in order totals; both source zeros and their normalized missing-unit values are visible. Unidentified buyers and absent Amazon order IDs are not fabricated.

See [waterfall](waterfall.csv), [normalization changes](normalization_changes.csv), [overlap evidence](iowa_part_overlap.csv), and [lead re-verification](lead_reverification.csv). Overlap matching-pair counts can exceed removed-row counts when the source itself repeats a line: removal preserves maximum within-part multiplicity.

## Institutional facts

The [source register](../../../docs/phase0_sources.md) distinguishes verified provisions from UNCONFIRMED dates, fees, notice timing, exceptions, channel eligibility and coverage. Iowa base-price equality does not prove absence of split-case costs. The state Austin competition change and City authority levels are recorded separately. These are audit limitations, not changes to the agreed model.

## Amazon title audit

The fixed-seed draw contains 200 families; 168 receive yes/yes title judgements and form the usable audited subset. That subset covers 2763 purchase lines and 1231 households. Counts and shares are in [coverage](amazon_pack_audited_coverage.csv).

This is explicitly an AI-assisted title-by-title review, without independent human or product-page confirmation. Capacity words, missed inner counts, assortments, unbranded products and apparel sizes are recorded failures/uncertainties. Unreviewed families are excluded. Agreement after selecting the reviewed subset is not an independent out-of-sample error rate.

## Literature scope

The [literature file](../../../docs/literature.md) uses 2020 onward for novelty positioning, as requested. Older references are checked only as background. Additive novelty and the specified combined architecture are retained; no model redesign is introduced.

## Recomputed plan facts

See [plan facts](plan_facts.csv) and [method sensitivity](slope_method_sensitivity.csv). Pooled and within-buyer-product slopes are different descriptive objects. Complete market years and calendar years are also distinguished. Changed values are flagged, not forced to match the brief. Transaction price modes are labelled paid-price diagnostics and are never substituted silently for posted schedules.

## Gate

**PASS WITH DOCUMENTED UNCONFIRMED FACTS** for the Phase 0 audit definition: field meanings documented; transaction counts reconcile; tests pass; institutional dependencies are sourced or explicitly UNCONFIRMED. See [test log](test_results.txt) and [run manifest](run_manifest.json). This gate is valid only with a successful current manifest.

Phase 1 has not started. No consumption, demand elasticity, causal threshold response or model-dependent decomposition is claimed. The agreed Phase 1–6 design remains as specified in the supplied brief and working principles.

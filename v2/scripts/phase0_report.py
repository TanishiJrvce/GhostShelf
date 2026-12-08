"""Generate the audit gate, lead register and plan status from executed outputs."""
from phase0_restart import *


def report():
    inv=read_csv(OUT/'raw_inventory.csv')
    recon=read_csv(OUT/'reconciliation.csv')
    water=read_csv(OUT/'waterfall.csv')
    checks=read_csv(OUT/'evidence_checks.csv')
    unknown_fields=read_csv(OUT/'unconfirmed_fields.csv')
    review=read_csv(OUT/'amazon_pack_audit.csv')
    coverage=read_csv(OUT/'amazon_pack_audited_coverage.csv')[0]
    assert not unknown_fields,'Fields still lack a dictionary entry'
    assert len(checks)==5 and all(r['status']=='PASS' for r in checks),'Exact Iowa overlap evidence incomplete'
    assert len(review)==200 and all(r['same_product'] in ('yes','no','unsure') and r['units_correct'] in ('yes','no','unsure') for r in review),'Title review incomplete'
    assert all(int(r['raw'])==int(r['verified'])+int(r['set_aside']) for r in recon)
    leads=[]
    def lead(market,name,result,evidence,status='REMEASURED'):
        leads.append(dict(market=market,lead=name,result=result,status=status,evidence=evidence,
            script='scripts/phase0_evidence.py unless stated',claim_level='CONSISTENT-WITH'))
    total_iowa=sum(int(r['rows']) for r in inv if r['market']=='iowa')
    lead('iowa','raw count',total_iowa,'raw_inventory.csv')
    overlap=read_csv(OUT/'iowa_part_overlap.csv')
    for r in overlap:
        lead('iowa','export overlap '+r['source_a'].split('::')[0],
            'part 4 tail '+r['first_a']+'..'+r['last_a']+' matches part 5 '+r['first_b']+'..'+r['last_b']+
            '; matching_pairs='+r['matching_pairs']+' (multiplicity can exceed copied rows)', 'iowa_part_overlap.csv; evidence_checks.csv','CONFIRMED FULL-RECORD EQUALITY')
    months=read_csv(OUT/'iowa_raw_format_monthly.csv')
    before=[r for r in months if r['month']<'2025-07']
    lead('iowa','state price/cost availability before July 2025',
        json.dumps(dict(cost_present=sum(int(r['cost_present']) for r in before),retail_present=sum(int(r['retail_present']) for r in before))), 'iowa_raw_format_monthly.csv')
    lead('iowa','RINV and negative bottles',
        json.dumps(dict(rinv=sum(int(r['rinv_rows']) for r in months),negative=sum(int(r['negative_bottle_rows']) for r in months),
            rinv_nonnegative=sum(int(r['rinv_nonnegative']) for r in months))), 'iowa_raw_format_monthly.csv','QUALIFIED: inspect prefix/sign discrepancies')
    lead('iowa','invoice granularity changes', 'Compare rows to invoice_ids before/from September 2025; preserved native ID, common order is labelled store-day proxy.',
         'iowa_raw_format_monthly.csv; iowa_invoice_patterns.csv')
    lead('iowa','late-2025 rounding',json.dumps([{k:r[k] for k in ('month','whole_dollars','whole_liters','whole_gallons','volume_discrepancies')} for r in months if r['month']>='2025-11']),
        'iowa_raw_format_monthly.csv','MEASURED BREAK; source-system cause UNCONFIRMED')
    lead('iowa','one paid price per item-month','Annual one-price shares and modal line shares measured; no inference that fees are absent.', 'iowa_paid_flatness.csv')
    lead('iowa','weekday deliveries','Order-date weekday counts measured; delivery weekday is UNCONFIRMED.','iowa_weekdays.csv','QUALIFIED: order date is not delivery date')
    lead('iowa','store identifiers stable','Before/after presence measured; legal entity continuity not established by a numeric identifier.', 'iowa_store_continuity.csv','QUALIFIED')
    lead('online_retail_ii','yearly sheet overlap','Per-sheet date bounds and cross-sheet copied rows recorded separately.', 'online_retail_ii_sheet_overlap.csv; waterfall.csv')
    lead('online_retail_ii','C cancellations and A adjustments','Prefix counts measured per source sheet; copied A rows counted once in the analytical ledger.', 'online_retail_ii_sheet_overlap.csv; waterfall.csv')
    lead('online_retail_ii','non-product stock codes','Named service/adjustment codes set aside; unfamiliar codes retained with a review flag.', 'online_retail_ii_nonstandard_codes.csv')
    lead('online_retail_ii','missing customer IDs','Missingness reported per sheet and overall; unidentified is not proof of guest status.', 'online_retail_ii_fields.csv; online_retail_ii_sheet_overlap.csv')
    lead('online_retail_ii','within-sheet repeats',json.dumps(read_csv(OUT/'online_retail_ii_repeats_within_sheet.csv')), 'online_retail_ii_repeats_within_sheet.csv','REMEASURED; retained, with source multiplicity preserved')
    lead('austin','channel and department encoding','PO/CT/DO observed; department segment has numeric and legacy variants. The naive substring count is not a verified department count.', 'austin_order_patterns.csv; austin_department_parse_evidence.csv','QUALIFIED')
    lead('austin','amount without physical units',json.dumps(read_csv(OUT/'austin_amount_only_raw.csv')), 'austin_amount_only_raw.csv; normalization_changes.csv')
    lead('austin','department PO cap',json.dumps(read_csv(OUT/'austin_channel_totals.csv')), 'austin_channel_totals.csv','DESCRIPTIVE: PO cap does not establish missing transactions are zeros')
    lead('austin','department-name field absent','No department-name field in the supplied schema.', 'raw_columns.csv')
    lead('amazon','tab-separated survey and linkage','TSV parsed independently; raw and verified linkage checks reported separately.', 'amazon_survey_without_raw_purchases.csv; amazon_raw_purchases_without_survey.csv; amazon_survey_without_purchases.csv')
    lead('amazon','no order number','No order key in schema; all normalized order IDs remain null.', 'raw_columns.csv; test_results.txt')
    lead('amazon','coverage outside 2018-2022',json.dumps(read_csv(OUT/'amazon_raw_years.csv')), 'amazon_raw_years.csv')
    write_csv(OUT/'lead_reverification.csv',leads)
    parts=['# Phase 0 restart — audit report','',
        'Built from scratch from the supplied raw files and checksum manifest. Legacy code and results are not inputs. Raw files remain unchanged. Scope ends at Phase 0.',
        '', '## Raw inventory and profiles','',
        f"All {len(set(r['file'] for r in inv))} supplied files match their baseline SHA-256 checksums. Each CSV member has an independently traceable faithful Parquet copy. CSV fields remain lexical strings; the original retail Parquet retains its source types.",
        '', 'See [raw inventory](raw_inventory.csv), [all field schemas](raw_columns.csv), the per-market `*_fields.csv`, `*_monthly.csv`, and `*_top_values.csv` files. Download dates and any unverified licences are explicitly marked UNCONFIRMED.',
        '', '## Cleaning and reconciliation','', '| Market | Raw transaction rows | Purchase lines | Set aside |','|---|---:|---:|---:|']
    for r in recon:
        parts.append(f"| {r['market']} | {int(r['raw']):,} | {int(r['verified']):,} | {int(r['set_aside']):,} |")
    parts += ['', 'Every transaction is in exactly one ledger partition. Returns, cancellations, nonmerchandise, invalid/nonpositive values and source-copy artifacts are retained separately with lineage. Amount-only Austin records remain in order totals; both source zeros and their normalized missing-unit values are visible. Unidentified buyers and absent Amazon order IDs are not fabricated.',
        '', 'See [waterfall](waterfall.csv), [normalization changes](normalization_changes.csv), [overlap evidence](iowa_part_overlap.csv), and [lead re-verification](lead_reverification.csv). Overlap matching-pair counts can exceed removed-row counts when the source itself repeats a line: removal preserves maximum within-part multiplicity.',
        '', '## Institutional facts','',
        'The [source register](../../../docs/phase0_sources.md) distinguishes verified provisions from UNCONFIRMED dates, fees, notice timing, exceptions, channel eligibility and coverage. Iowa base-price equality does not prove absence of split-case costs. The state Austin competition change and City authority levels are recorded separately. These are audit limitations, not changes to the agreed model.',
        '', '## Amazon title audit','',
        f"The fixed-seed draw contains {len(review)} families; {coverage['eligible_families']} receive yes/yes title judgements and form the usable audited subset. That subset covers {coverage['matched_lines']} purchase lines and {coverage['matched_households']} households. Counts and shares are in [coverage](amazon_pack_audited_coverage.csv).",
        '', 'This is explicitly an AI-assisted title-by-title review, without independent human or product-page confirmation. Capacity words, missed inner counts, assortments, unbranded products and apparel sizes are recorded failures/uncertainties. Unreviewed families are excluded. Agreement after selecting the reviewed subset is not an independent out-of-sample error rate.',
        '', '## Literature scope','',
        'The [literature file](../../../docs/literature.md) uses 2020 onward for novelty positioning, as requested. Older references are checked only as background. Additive novelty and the specified combined architecture are retained; no model redesign is introduced.',
        '', '## Recomputed plan facts','',
        'See [plan facts](plan_facts.csv) and [method sensitivity](slope_method_sensitivity.csv). Pooled and within-buyer-product slopes are different descriptive objects. Complete market years and calendar years are also distinguished. Changed values are flagged, not forced to match the brief. Transaction price modes are labelled paid-price diagnostics and are never substituted silently for posted schedules.',
        '', '## Gate','',
        '**PASS WITH DOCUMENTED UNCONFIRMED FACTS** for the Phase 0 audit definition: field meanings documented; transaction counts reconcile; tests pass; institutional dependencies are sourced or explicitly UNCONFIRMED. See [test log](test_results.txt) and [run manifest](run_manifest.json). This gate is valid only with a successful current manifest.',
        '', 'Phase 1 has not started. No consumption, demand elasticity, causal threshold response or model-dependent decomposition is claimed. The agreed Phase 1–6 design remains as specified in the supplied brief and working principles.']
    (OUT/'REPORT.md').write_text('\n'.join(parts)+'\n',encoding='utf-8')
    source=(ROOT/'docs/phase0_sources.md').read_text(encoding='utf-8')
    for market in ('iowa','austin'):
        heading='## '+market.title()+' rules'
        body=source.split(heading,1)[1].split('\n## ',1)[0]
        (CARDS/(market+'_rules.md')).write_text('# '+market.title()+' rules\n'+body+
            '\n\n## Facts the analysis can rely on\n\nUse only the sourced provisions above, with the stated date/scope. Data diagnostics are in results/p0/restart.\n\n## Facts still uncertain\n\nAll items labelled UNCONFIRMED above remain open; no historical rule or source-system cause is inferred from a pile or format break.\n',encoding='utf-8')
    (ROOT/'docs/phase0_restart.md').write_text(
        '# Active build plan\n\nPhase 0 was rebuilt from scratch. The current evidence is [the audit report](../results/p0/restart/REPORT.md), with a successful run manifest required. Earlier scripts/results are preserved but are not inputs or current evidence.\n\n'
        'The owner’s [working principles](working_principles.md) govern the build. Additive novelty is accepted; novelty review starts at 2020. The combined architecture and its two RL uses are fixed.\n\n'
        'The command is `python v2/scripts/run_phase0.py` from the repository root. It checks hashes, converts faithful copies, profiles fields, builds separate ledgers, remeasures the leads and plan facts, records the title audit, writes cards and runs tests. Any failure leaves a FAILED manifest and no successful gate. All numerical report content is generated from those scripts.\n\n'
        'Phase 0: completed audit, with institutional unknowns recorded. Phase 1: not started. Phase 2: not started. Phase 3: not started. Phase 4: not started. Phase 5: not started. Phase 6: not started. The seven-phase ordering in the supplied brief supersedes older abbreviated README plans.\n',encoding='utf-8')


if __name__=='__main__':report()

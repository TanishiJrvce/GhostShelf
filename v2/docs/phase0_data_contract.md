# Phase 0 data contract

Read this with the source-specific data cards. This contract separates the source's observations from the analysis's interpretation. The model architecture is unchanged.

## Faithful copies

`data/interim/restart/<market>` preserves every raw record and original column. CSV inputs are read as strings so identifiers, empty strings, precision and text are not changed by type inference. The supplied retail Parquet retains its original types. `_p0_source` identifies the raw file and ZIP member; `_p0_row` is its one-based data-record position, excluding the header. Multiline quoted records occupy one position. These are lineage fields, not economic identifiers.

The raw inventory records checksums, source URLs, licence status, file modification times, field types and row counts. A local timestamp is not an authenticated download date. No file under `data/raw` is edited or replaced.

## Common line tables

| Field | Meaning |
|---|---|
| `market` | Source market; required before interpreting units, prices or IDs. |
| `line_id` | Market + raw source + raw position. Stable for this checksum-locked snapshot; not a claim that a native invoice is unique. |
| `source`, `source_row` | Raw lineage, enabling an exact return to the faithful copy. |
| `order_id`, `order_kind` | A recorded order where available; a labelled store-day proxy in Iowa; null in Amazon. A proxy is not a recovered delivery/trip. |
| `native_order_id` | Source invoice/order string, separately retained even when its granularity changes. |
| `date` | Recorded order/invoice/award/purchase date for the market, never silently relabelled delivery or consumption date. Source timestamp precision remains in the faithful table. |
| `buyer` | Recorded store/customer/participant key, or a clearly qualified Austin numeric department candidate. Missing IDs remain missing. |
| `product` | Iowa item, retail stock code, Amazon ASIN/ISBN, or Austin commodity. The Austin identifier does not guarantee SKU equivalence. |
| `quantity`, `quantity_unit` | Physical/source units where observed. Iowa bottles; retail items; Amazon listing units; Austin source unit-of-measure. Physical pack contents are a separate inference. |
| `price_paid`, `price_paid_provenance` | Recorded transaction unit-price field, or explicitly the Iowa line-sales/bottles calculation. In Austin this common-format name holds the purchase order's unit price: actual invoice payment is not observed. Inclusion of fees, tax and other costs is not assumed. |
| `amount` | Recorded line amount in Iowa/Austin; quantity times recorded unit price in retail/Amazon. Not an observed household consumption flow or a complete contract value. |
| `currency` | GBP for Online Retail II; USD for the other sources. No cross-currency amounts are pooled or converted. |
| `posted_price`, `posted_price_provenance` | Iowa's recorded state bottle selling-price field when available. Otherwise unobserved. A paid-price mode does not fill this field. |
| `pack_size` | Iowa bottles per case when recorded; otherwise missing in the common line ledger. Amazon title-derived pack counts live in a separate, audited table and are not imputed into every purchase. |
| `channel` | Observed/candidate purchasing channel. Identified vs unidentified retail customers are not claimed to be two posted price lists. |
| `product_group`, `vendor` | Recorded category and supplier where present. Missing source information is not invented. |
| `title` | Source item description, retained for review and pack inference. |
| `flags` | Explicit limitations on interpretation; multiple flags can apply. They do not by themselves remove the line. |
| `source_repeat_count` | Exact-record multiplicity within the physical source, or within the retail worksheet. Repeated members carry `within_source_repeat_candidate`; multiplicity alone does not establish an artifact. |
| `duplicate_artifact` | Source-copy classification, with demonstrated cross-part/sheet provenance. Repeated text alone is not sufficient to remove an Amazon purchase or an Austin line. |
| `is_return`, `is_nonpurchase` | Sign/prefix and named nonmerchandise/adjustment indicators, retained independently of final disposition. |
| `disposition` | Mutually exclusive partition: purchase, demonstrated source copy, return/cancellation, nonmerchandise/adjustment, invalid/nonpositive, or order-identity conflict. |

Austin also retains `quantity_recorded`, `price_recorded`, `raw_department_segment`, and `buyer_pattern`. When both recorded units and price are zero but the amount is positive, the normalized physical units/price are missing, the source zeros remain visible, and the amount remains usable. This transformation is counted in `normalization_changes.csv`; it is not a removed row. Legacy department patterns remain unresolved rather than automatically merged.

## Reconciliation and eligibility

For each market, raw transaction rows equal purchase rows plus all set-aside rows. Auxiliary survey and question-dictionary rows are inventoried separately; they are not counted as purchase lines. The exclusive dispositions have a fixed precedence, so a copied cancellation counts once in the waterfall while still preserving its sign/prefix flags.

`verified.parquet` means the line passed the stated purchase-record rules; it does not establish consumption, a posted menu, complete buyer coverage or causal identification. `set_aside.parquet` preserves the other records and their raw lineage. A zero-priced acquisition is retained separately because this positive-price purchase sample does not support its logarithms; it is not erased from the source.

The Amazon audit keeps its initial candidate parser and errors reproducible, then applies semantic restrictions and explicit title judgements. Capacity counts, uncertain inner counts, assortments and missing apparel variants are not guessed. Only reviewed yes/yes families that also pass the stricter parser are eligible. The review digest prevents reuse on a different sample. This is an AI-assisted title audit; it does not substitute for independent physical-product validation.

## Execution

`run_phase0.py` begins with representative CPU fixtures. Stages fail visibly, and exports replace completed files atomically. A RUNNING or FAILED manifest never authorizes the report as a completed gate. Tests check count reconciliation, IDs, value domains, order ownership, lexical CSV round trips and important market-specific cases. The manifest records the source code hashes, interpreter, dependency and device; the audit uses no GPU.

Data interpretation follows the owner's domain-first principles. Unconfirmed institutional facts are named in the source register; they are not filled using a convenient pattern in the records. Later modelling phases require their own agreed gates.

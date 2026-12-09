# All tasks, Phase 0 to Phase 6: for an agent, built from scratch

Give these to an agent in order. They describe what to do and the intended outcome, not how to code it. The agent builds everything itself; no code from earlier attempts is reused.

Phases, as in the plan doc's build plan: 0 audit, 1 exhibits, 2 schedules and order cycles, 3 model-free estimates, 4 decoder, 5 inference, 6 economics and write-up. Each phase ends at a gate; the plan doc is updated at every gate, before the next phase starts.

## Context the agent needs first

- **Read** `docs/project_prompt.md`: the whole project, its question, the four markets and the model.
- **Raw data** (never edit): `data/raw/` holds the four markets' files as downloaded. Their checksums are in `docs/raw_checksums.txt`.
  - `iowa/iowa2021.zip` … `iowa2025.zip`: five CSV parts per year.
  - `online_retail_ii/online_retail_II_raw.parquet`
  - `austin/austin_po_2021plus_raw.csv`
  - `amazon/amazon-purchases.csv`, `amazon/survey.csv`, `amazon/fields.csv`
- **Phase 0's purpose:** before any analysis, establish what every record means, clean it with every dropped row accounted for, and verify the institutional rules each market runs under. Nothing is modelled in Phase 0.
- **Phase 0 gate (the definition of done):** every field of every market is documented; the cleaning waterfall reconciles exactly to the raw row counts; the institutional facts the design depends on are sourced or marked UNCONFIRMED.

## Rules for every task

- Every number reported must come from code run on the files, kept as a script. No hand-copied numbers.
- Every fact about the world (laws, prices, rules) needs a source link plus the section. If a primary source can't confirm it, write UNCONFIRMED.
- Report problems; don't hide them. A data problem found is a result.
- Code needs tests that check its outputs (counts reconcile, ids unique, no impossible values), and runs from the command line.
- No new downloads without asking the user.
- Write outputs only where each task says.

## Findings from a first look, to re-verify, not trust

A quick earlier profile found the following. Each must be re-checked by the agent's own code, and confirmed or corrected in the data cards.

**Iowa**
- About 14.42M raw rows over 2021–2025.
- About 15% of rows in 2021 and 2022, and about 18% in 2025, appear to be exact repeats: the last CSV part of each year seems to repeat the tail of the part before it.
- Returns have invoice numbers starting "RINV" and negative bottles.
- The state bottle cost and retail price columns are empty until July 2025.
- From September 2025 the invoice number format changes (it then identifies a whole order).
- In November–December 2025, money and volume fields appear to be rounded to whole numbers.
- Paid price per bottle equals one posted price on about 99.5% of item-months in 2021–2024.
- Orders are delivered on weekdays.
- Store numbers appear stable across the 2025 change.

**Online Retail II**
- The two yearly sheets overlap on 1–9 December 2010.
- Cancellations have invoice numbers starting "C"; three rows starting "A" are bad-debt adjustments.
- Some stock codes are not products (postage, fees, samples).
- About 23% of lines have no customer ID (guests).
- About 12,000 rows are exact duplicates within a sheet.

**Austin**
- Order numbers appear to encode the channel (PO = department purchase, CT = central purchase order, DO = delivery order on a master agreement), the department, and a date.
- About 55% of lines carry an amount but no quantity or unit price.
- Department purchase orders never exceed $5,000.
- There is no department-name field.

**Amazon**
- `survey.csv` is tab-separated, with one row per household (5,027); all households link to purchases.
- There is no order number.
- Coverage is 2018–2022, plus 39,923 purchases in 2023 and one in 2024.

---

# Phase 0: audit

## Task 1: Raw inventory and provenance

**Do:** confirm every raw file against its checksum. For each market, record:
- the source;
- the download date (from file metadata, or ask the user);
- the licence;
- the exact raw row count per file;
- the column list with types as read.

Convert the raw files into a fast, faithful format (one row per raw row, nothing dropped or altered) so later steps can reconcile to it.

**Outcome:** `results/p0/raw_inventory.csv` (file, rows, columns, checksum OK) and the faithful copies under `data/interim/`.

## Task 2: Field profiles, one market at a time (Iowa first)

**Do:** for every column, measure:
- missing or empty share;
- values that fail to parse;
- zeros and negatives;
- range and top values;
- how it changes over time, month by month. Format changes are the main risk.

For each market, determine from the data:
- what one row is;
- what an order, a buyer and a product are;
- whether the price is posted or paid, and per unit, case or line;
- what quantity counts (bottles, cases, packs, items, dollars);
- how returns and cancellations appear;
- whether any repeats are genuine or artifacts.

Re-verify every finding in the list above.

**Outcome:** one profile output per market under `results/p0/`, and a list of problems found, each with its evidence.

## Task 3: Cleaning rules and verified lines, with a waterfall

**Do:** write the cleaning rules each market needs. Each rule must:
- follow from a problem found in Task 2;
- be stated in one sentence with its reason.

Then build "verified lines" for every market in one common format: market, line id, order id, date, buyer, product, quantity, price paid, posted price if known, pack size if known, channel or price list, product group, vendor. Extra market-specific columns are allowed.
- Rows that are not purchases (returns, cancellations) go to separate tables; they are not deleted.
- Problems that can't be fixed are flagged on the row, not dropped silently. Example: the rounded prices in late-2025 Iowa.

**Outcome:**
- `data/lines/<market>` files;
- `results/p0/waterfall.csv`: each step, rows removed or set aside, rows remaining, reason;
- tests showing that, for every market, raw rows minus everything removed equals the verified lines exactly;
- tests that line ids are unique, quantities and prices are positive, and each order belongs to one buyer and one date.

## Task 4: Austin's rules, dated and sourced

**Why:** Austin's dollar thresholds create notches where orders should pile up just below. A wrong threshold or date means measuring the wrong thing. Any change during 2021–2026 is a second natural experiment.

**Starting leads (verify):**
- City pages show bands: up to $3,000 (single quote); $3,000.01–$5,000 (three quotes); $5,000.01 to a "competitive threshold" (central approval); above it (formal solicitation and City Council approval).
- City training decks from 2025–2026 give the competitive threshold as $78,000, "going to $100,000 in FY2026".
- A $50,000 trigger exists for minority- and women-owned business subcontracting goals.
- Texas SB 1173 (2025) raised the state threshold in Local Government Code 252.021 from $50,000 to $100,000 from 1 September 2025.

**Answer:**
1. Each threshold's value and effective dates for January 2021 to 2026, and what authorised each change.
2. What a threshold applies to: one order, a requisition, a total over a period, or a contract's expected value.
3. The rules against splitting (City and state wording).
4. The exemptions.
5. When departments may use master agreements, and whether delivery orders are subject to the bands.
6. Procurement-card limits, and whether card purchases appear in this data. If they don't, small purchases are missing.

Then **check the data against the rules:** count purchase orders just below and above each threshold, by fiscal year and channel, and show whether the piles sit where the rules say and move when a threshold moves. This is a description, not the Phase 1 bunching estimate.

**Outcome:** `docs/data_cards/austin_rules.md` with a dated threshold table and sources, plus the counts table.

## Task 5: Iowa's rules, sourced

**Why:** Iowa is the flagship market and is treated as having no quantity discount. The demand response is measured from posted price changes and temporary cuts. That is valid only if:
- stores face one price whatever quantity they order;
- we know whether they see price changes in advance;
- they buy all their spirits through the state.

**Starting leads (verify):** Iowa Administrative Code 185-8.6 lets suppliers make permanent price changes and temporary price reductions, each filed at least 20 business days ahead. A price list is published monthly.

**Answer:**
1. Do licensed stores have to buy all spirits through the state? What are the exceptions?
2. How the store price is set from supplier cost: the markup, rounding, fees, any split-case charge, quantity discount or minimum order.
3. When price changes and temporary cuts take effect, and how long cuts last.
4. Whether stores see upcoming prices before they apply, and when.
5. How ordering and delivery work: frequency, days, cut-offs, minimums.
6. The 2025 system change and the late-2025 rounding: known? fixed since?

Then **check the data against the rules:**
- Does the paid price per bottle ever depend on quantity, or on full versus partial cases?
- On which days of the month do posted prices change?
- Can temporary cuts be seen?
- Does each store's ordering follow a weekly cycle once repeats are removed?

**Outcome:** `docs/data_cards/iowa_rules.md`, ending with "facts the analysis can rely on" and "facts still uncertain".

## Task 6: Amazon pack families and the 200-family audit

**Why:** Amazon gives no pack-size field. The consumer quantity schedule must be built by reading pack sizes from titles and grouping the same product sold in different pack sizes. Wrong groupings create a fake schedule.

**Do:**
1. Design a rule for reading units per purchase from titles ("Pack of 6", "24 Count", "12-Pack", "Pack of 2" with "12 Count"). Test it on at least 15 titles whose answer is known, including traps such as "12 oz bags", which is a size, not a count.
2. Design a family rule that groups listings of the same product differing only in pack size. Item size (oz, ml) must stay part of the product's identity.
3. Report coverage: the share of purchases and households in families.
4. Draw 200 families at random with a fixed seed. For each, judge from the titles: same product? (yes/no/unsure); units parsed correctly? (yes/no, with the correct number).
5. Report the share correct and the main failure modes, and tighten the rules until the audited error rate is acceptable. Results will be reported on the audited subset.

**Outcome:**
- `results/p0/amazon_pack_families` (the families);
- `results/p0/amazon_pack_audit.csv` (the 200 judgements);
- a section in the Amazon data card.

## Task 7: Literature check and references

**Do:**
1. Verify every reference the project cites, listed in `docs/project_prompt.md` and in the plan's sources: full citation, link, the relevant result, and whether we cite it correctly. Norets (2012) is uncertain.
2. Search for the closest prior work on:
   - inferring inventory or ordering costs when inventory is unobserved;
   - structural models of business ordering, quantity discounts or joint replenishment estimated on transaction data;
   - neural networks that approximate dynamic economic models inside estimation;
   - amortised or simulation-based inference for economic models, and its failure under misspecification;
   - the equivalence of maximum-entropy inverse reinforcement learning and logit dynamic discrete choice;
   - empirical tests of cost-based pricing versus screening in quantity discounts;
   - bunching at US procurement thresholds, especially threshold changes used as experiments.
3. Give a half-page verdict: is the model's combination new, which paper is closest, and what would a referee accept as new?

**Outcome:** `docs/literature.md`.

## Task 8: Re-measure the facts the plan relies on

**Why:** several numbers in the plan were computed by earlier code on data that still contained the repeated rows and other problems. They must be recomputed on the verified lines.

**Recompute, each with its method stated:**
- Iowa: products per order day; the share of gaps between a store's orders that are exactly 7 days, and the share that are a multiple of 7.
- Online Retail II: products per invoice; the share of product-months with a posted price change.
- The order-size slope on usage, measured on the same period versus usage from the previous year, and on Iowa also instrumented by the year before (plan values: Online Retail II 0.81 vs 0.55; Iowa 0.54 vs 0.38; instrumented 0.48).
- The slope of order size on the gap to the next order (plan: Iowa 0.38, Online Retail II 0.13).
- The share of Iowa item-months with a price rise, by calendar month (plan: 0.7–1.0% in November–December against 1.3–2.2% earlier in the year).
- Austin's counts of lines, orders, departments and vendors.

**Outcome:** `results/p0/plan_facts.csv`: fact, plan value, recomputed value, changed? Every changed number is flagged for the plan doc.

## Task 9: Data cards and the gate

**Do:** write one data card per market in `docs/data_cards/<market>.md`, covering:
- provenance;
- what a row, an order, a buyer and a product are;
- every field's meaning;
- the cleaning waterfall;
- price and quantity semantics;
- time coverage and format changes;
- the institutional rules (linking Tasks 4–5);
- known problems and how each is handled.

Then check the gate:
- every field documented;
- the waterfall reconciles;
- all tests pass;
- the institutional facts are sourced or marked UNCONFIRMED.

**Outcome:**
- the four data cards;
- a one-page `docs/phase0_report.md` that lists the gate checks with pass/fail, every changed plan fact (Task 8), and every design consequence. For example:
  - Austin's thresholds differ from the plan's $3k / $5k / $50k: there is also $78,000 moving to $100,000.
  - Iowa's late-2025 prices are rounded, which affects using 2025 as the test year.
- the plan doc's "Four markets" and "Risks" sections updated to match, so they describe what the data actually are.

**Phase 0 order:** Tasks 1 -> 2 -> 3 in sequence; Tasks 4, 5 and 7 are research and can run any time; Task 6 and Task 8 need Task 3; Task 9 last.

---

# Phase 1: exhibits (what the data can answer before any model)

Each exhibit gets a script, a figure or table under `results/p1/`, a one-sentence finding with a claim level (ESTABLISHED / CONSISTENT-WITH / PROMISING / NOT ESTABLISHED), and the boring explanation it was checked against. The plan doc's "Data audit and exploratory analysis" section lists X1-X12.

## Task 10: Schedule exhibits (X1, X2)

**Do:** X1, posted price per unit against quantity for typical products: Online Retail II's tiers by price list, Amazon's price per item across pack sizes, Austin contract items. X2, measured price change month to month two ways (the average price paid versus the posted price), and how much of the difference is the mix of tiers bought.
**Outcome:** how much schedules differ across products, and how wrong paid-price averages are on real menus (the mix bias, Q1).

## Task 11: Order-structure exhibits (X3, X4, X5)

**Do:** X3, order-size histograms with schedule breaks, case sizes and pack sizes marked: how much piling is packaging. X4, order size against usage measured in the previous year (and instrumented by the year before), within product, log scales, split by the previous year's ordering frequency; the expected pattern is slope 0.5 for slow products rising to 1 for products ordered every week. X5, this order's size against the wait until the next order, within buyer-product pairs, with the wait counted in order cycles.
**Boring explanations to test:** product mix (compare within product); spells cut off by the data window; seasonality.
**Outcome:** the square-root and order-cycle patterns, measured without the usage-from-the-same-orders trap.

## Task 12: Threshold exhibits (X6, X7)

**Do:** X6, Austin purchase-order totals around every threshold Phase 0 confirmed ($3,000, $5,000, $50,000, $78,000 and $100,000 by date), open-market orders and delivery orders separately, and before and after any threshold change. X7, for orders just below a threshold: fewer units than usual, a second order to the same vendor within days, or a move to a contract.
**Boring explanations:** round-number pricing (compare with $4,000 and $10,000).
**Outcome:** where piles and holes sit, whether they move with the rules, and which avoidance channel carries them.

## Task 13: Price-event and consumer exhibits (X8-X12)

**Do:** X8, event studies around posted price changes (Iowa first), outcomes: units per order line, number of order lines, total units, with control products and a placebo. X9, Iowa temporary price cuts: units in the cut month and the months after (spike then dip means buying ahead). X10, Amazon price per item across pack sizes within audited families. X11, pack size chosen by household income and size. X12, weekly multi-unit and large-pack share around March 2020, by income.
**Outcome:** model-free evidence on timing versus extra demand, and on who uses bulk discounts.

## Task 14: Phase 1 gate

**Do:** a one-page `docs/phase1_report.md`: each exhibit's finding and claim level; the research questions Q1-Q6 re-ranked by what the exhibits support; anything that changes the design. Update the plan doc.

---

# Phase 2: schedules, entities and order cycles (pipeline layers 3-5; model Step 1)

## Task 15: Entities

**Do:** build the tables of orders (what each institution counts as one order; for Iowa a store's delivery day), buyers with their recorded attributes (Iowa store location and size, Amazon income and household size, Austin department), and products and product lines (Online Retail II stock codes, Amazon pack families, Austin commodities and contract items).
**Outcome:** stored entity tables with tests (every line maps to one order, buyer and product).

## Task 16: The menu learner (model Step 1)

**Do:** from transaction prices alone, learn each product's posted schedule for every month and price list: where the price breaks are, how big each step is, and whether a discount applies to all units or only beyond the break. Breakpoints may be shared within product groups; the fit must be robust to outlying prices and end as a readable price list. On Iowa it must learn no steps (a built-in check); on Amazon it learns the price-per-item curve over pack sizes. Freeze it once it passes.
**Outcome:** a schedule table giving the cost of every orderable quantity for each product, month and price list. Gate: the learned schedules explain at least 95% of lines in markets with posted prices, and Iowa's is flat.

## Task 17: Austin bunching detector

**Do:** without being told the law, search the distribution of purchase-order totals for piles and holes, by period and channel, and compare what it finds with the thresholds confirmed in Phase 0, including the move from $78,000 to $100,000.
**Outcome:** a table of detected discontinuities against legal thresholds. A detector that rediscovers the law from orders alone is an exhibit in its own right.

## Task 18: Order cycles

**Do:** for every buyer-product pair: the sequence of orders with size, the gap to the next order (in days and in the buyer's order occasions), the schedule faced at each order, usage measured in an earlier period, and flags for spells cut off by the start or end of the data.
**Outcome:** the order-cycle table the model-free estimates and the model read.

---

# Phase 3: model-free estimates

These are the targets the model must reproduce later (Step 5 of the model). Every estimate has an interval.

## Task 19: Bunching estimates

**Do:** the excess mass at Online Retail II tier breaks; at Iowa case sizes (packaging, not price); and at each Austin threshold, with the hole above it converted into a cost in dollars, plus the split of bunched orders into shaving, splitting and channel switching. Use the threshold change as a second experiment.
**Outcome:** notch costs and avoidance shares (Q4).

## Task 20: Event studies by horizon

**Do:** around Iowa posted price changes, the response over 1, 3, 6 and 12 months, with item seasonality controlled. The part that fades as the horizon lengthens is timing; what persists is the demand response. Around temporary cuts, the dip after the spike measures buying ahead. Repeat where possible on Online Retail II (markdowns, the September 2011 repricing) and Amazon.
**Outcome:** short-run versus long-run responses and the timing share (Q2).

## Task 21: Inventory slopes and the switch point

**Do:** the square-root slope with out-of-period usage and an instrument; the usage level at which products switch to weekly ordering, and whether it falls as bottle price rises (theory says roughly in proportion to 1 over price); the order-size-to-gap slope.
**Outcome:** the ordering-cost-to-holding-cost ratio estimated without a model (Q3).

## Task 22: Placebos (gate)

**Do:** fake thresholds at $4,000 and $10,000; fake price-change dates; schedules shuffled across months. **Gate:** the placebos show nothing; then report Phase 3 and update the plan doc.

---

# Phase 4: the decoder (model Step 2), built in simulation only

Read the plan doc's Model section first. The decoder is an optimal buyer with random decision noise; it is trained only on simulated problems and frozen before it sees any real data.

## Task 23: Exact soft dynamic programme for one product

**Do:** solve, exactly, the weekly ordering problem of one product: the state is stock (and price state); each week the buyer skips or orders a quantity from the orderable set (whole units, case multiples, packs); costs are the shared order cost, the line cost, the purchase cost under any schedule (flat, tiers, packs), holding, stockout and focal quantities; decisions carry logit noise with scale sigma, so the output is the probability of every action. Include the buyer's expectation of future prices.
**Check:** on simulated buyers it reproduces the theory (square-root sizes, weekly ordering for fast products, piling at tier breaks).
**Outcome:** the reference solver, which is also the data generator for every recovery test.

## Task 24: Surrogate network

**Do:** solve the exact programme at thousands of sampled parameter and schedule settings and train a network to reproduce its action probabilities, smooth in its inputs so gradients pass through it. Record the training range; buyers later inferred outside it get flagged.
**Gate (V1, part 1):** on held-out settings it matches the exact solver's action probabilities and simulated order sequences, not only average cost.

## Task 25: Whole-trip basket policy (maximum-entropy RL)

**Do:** extend to the whole weekly trip: whether to place an order at all, which products to include, how much of each, with a shared order cost. Train the policy by maximum-entropy reinforcement learning (its temperature is sigma, so its probabilities are the logit choice model, not exploration noise).
**Gate (V1, part 2):** on baskets of two or three products it matches the exact soft programme. If it cannot, fall back to modelling the products given the weeks the store actually ordered, solved exactly, and record the change in the plan doc.

## Task 26: Freeze and report

**Do:** freeze the decoder, and write what it reproduces, its accuracy against the exact solver, and its training ranges. Update the plan doc.

---

# Phase 5: inference (model Steps 3-4) and validation

## Task 27: Simulated worlds

**Do:** with the exact solver (never the network), generate order histories from known parameters: buyer costs, sigma, consumption level and seasonality, shared basket shocks, starting stock, demand response epsilon. Shape them like Iowa and Online Retail II. Also build misspecified worlds: wrong price expectations, rule-of-thumb ordering, purchases from other suppliers.
**Outcome:** the test beds for recovery.

## Task 28: Encoder and demand

**Do:** an encoder that reads a buyer's whole order history and outputs distributions over each product's consumption (a level, seasonality and a few shared shocks; it may not move freely week to week), starting stock, and the buyer's costs and sigma; and a demand equation in which consumption responds only to the posted price level, with seasonality. Train both through the frozen decoder by amortised variational inference, with explicit priors. Dollar purchase costs anchor the scale; where posted price variation is thin, report cost ratios.
**Outcome:** a trained inference model.

## Task 29: Recovery and misspecification (gate)

**Gate (V2):** on simulated worlds, 90% intervals cover the true values in about 90% of datasets. Then V3: report how wrong the model is in the misspecified worlds.

## Task 30: Fit the markets and validate

**Do:** fit Iowa first, then Online Retail II, then Amazon (decoder only, pack choice given a schedule, no consumption inference). Then:
- V4: refit under different priors on starting stock and consumption; report which conclusions survive.
- V5: compare the model's estimates with Phase 3's.
- V6: predict next year's order histories against last year's frequencies, a static per-purchase choice model and a gradient-boosted forecaster.
- V8: each Iowa year, and Online Retail II year 1 against year 2.
Uncertainty by a bootstrap over buyers.
**Outcome:** fitted markets with every validation result reported, whichever way it falls. Update the plan doc.

---

# Phase 6: economics, designs and write-up (model Step 6)

## Task 31: Decomposition and counterfactual schedules

**Do:** hold inferred consumption fixed and change the schedule (repackaging: consolidation and timing); move consumption through epsilon (real demand). Counterfactuals: Iowa's flat price replaced by Online Retail II-style tiers; Online Retail II's menu flattened; Amazon without pack discounts. Report units over the horizon, orders per year, order size and stock held.
**Outcome:** the headline split (Q2), labelled as conditional on the model's restriction that only the price level moves consumption.

## Task 32: The fully optimising buyer (RL agent outside the model)

**Do:** an RL agent that solves each store's ordering problem under the inferred costs with no decision noise and full foresight; compare its costs with the model's buyers.
**Outcome:** the value of fully optimised ordering under the inferred costs, labelled model-dependent, not as evidence that stores are inefficient.

## Task 33: Why the menu exists (Q6)

**Do:** on Online Retail II, test whether tier discounts match the per-order savings implied by inferred buyer costs (cost-based pricing) or whether tier breaks sit where inferred buyer types separate (screening).
**Outcome:** evidence on the seller's motive, stated as evidence, not proof.

## Task 34: Research designs and ablations

**Do:** run the seven designs in the plan doc (schedule ladder; static against dynamic; fully optimised buyer; why the menu exists; synthetic worlds; transfer across years and markets; natural experiments) and the six ablations (fixed tiers instead of the learned menu; paid instead of posted prices; products one at a time instead of baskets; myopic buyers; no buyer differences versus a mixture versus the encoder; attributes only versus full history), plus the free-decoder gap. Each is read as an economic finding.
**Outcome:** a results table per design and ablation, each with a claim level.

## Task 35: Welfare and who gains (Q5)

**Do:** costs and benefits of each schedule by buyer size (Iowa, Online Retail II) and by household income and size (Amazon: inferred holding costs by income; foregone bulk discounts; who stockpiled in March 2020).
**Outcome:** incidence results.

## Task 36: Claims register and paper

**Do:** a claims register (`results/claims_register.csv`): every number to be reported, its claim level, the script or run that produced it, and the checks it passed. Write the paper from the register only. Final update of the plan doc; a learning-log entry recording what was done and who did it.
**Gate:** every number in the paper traces to the register.

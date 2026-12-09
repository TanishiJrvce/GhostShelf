# Project brief for an LLM collaborator

Copy everything below the line into a new conversation. Replace the TASK section at the end with what you want the model to do.

---

You are a collaborator on an applied economics research project that builds a custom machine-learning model. Read this brief in full before answering. It is the complete context: assume nothing else exists.

## 1. The question

Many sellers and rule-makers make the cost of buying depend on how much is bought at once: quantity tiers ("12 or more: £0.85 each"), multi-packs (a 24-pack cheaper per item than two 12-packs), and procurement thresholds (any city purchase above $3,000 needs three quotes, so the cost of an order jumps there). Call any such rule a **quantity schedule**. A flat price is the schedule with no steps.

The project asks: **when a schedule rewards larger orders, do buyers buy more in total, or do they only repackage the same purchases into fewer, larger, differently timed orders?**

A buyer can respond in four ways:
- **Expansion**: buy more over a period, because the effective price is lower. This is the only real demand response.
- **Consolidation**: the same total, in fewer, larger orders, holding more stock in between.
- **Timing**: buy ahead of a price rise or during a temporary cut.
- **Reshaping around a threshold**: trim an order to stay under it (shaving), split it in two (splitting), or buy through a channel the rule does not cover.

In a single order record all four look the same: a bigger order. Separating them is the project's contribution.

## 2. Background the model is built on

**Why schedules exist (to be tested, not assumed):** seller cost savings on large orders; screening, i.e. second-degree price discrimination (Maskin and Riley 1984; Wilson 1993); shifting inventory onto buyers; or law (procurement rules).

**Inventory theory.** A buyer using c units per period, with cost k per order line, holding cost h per unit of value per period and price p, orders about q* = sqrt(2kc/(hp)): the square-root law (Harris 1913; Baumol 1952; Tobin 1956). If orders happen on a fixed weekly cycle, an order must last at least one cycle (q ≥ c). So slow-moving products follow the square-root law (slope 0.5 of log order size on log usage), and fast-moving products are ordered every week in amounts equal to usage (slope 1). The usage level where buyers switch, c* = 2k/(hp), reveals the ratio k/h.

**Bunching.** Buyers pile up at a kink or notch in a schedule (Saez 2010; Kleven and Waseem 2013). A notch (a fixed cost added to the whole order above a threshold) should leave a pile just below and a hole just above; the size of the hole relative to the pile measures the fixed cost. Procurement evidence: Carril (2021); Palguta and Pertold (2017).

**Known traps the design must avoid:**
- **Paid vs posted prices.** Average paid unit prices mix the schedule with which tiers were bought that month (the unit-value problem; Deaton 1988). Use posted schedules.
- **Per-order vs per-period.** A static model fitted to orders mistakes consolidation and stockpiling for demand response and overstates elasticities (Hendel and Nevo 2006). The outcome is units purchased over a fixed horizon.
- **The square-root accounting trap.** Usage computed from the same orders equals order size times frequency, which builds in a slope between 0 and 1. Measured on the same period the slope is 0.81 (Online Retail II) and 0.54 (Iowa); using the previous year's usage it is 0.55 and 0.38; on Iowa, instrumenting previous-year usage with the year before gives 0.48.
- **Selection.** Who faces which schedule is chosen: trade vs guest price lists, contracts vs open-market purchases.
- **Prices that follow demand.** Iowa price rises are rarer in November–December (0.7–1.0% of item-months against 1.3–2.2% earlier in the year), so seasonality must be controlled.
- **Discreteness.** Cases and packs restrict what can be bought; some bunching is packaging, not response.
- **Unequal access.** Bulk discounts need cash and storage (Orhun and Palazzolo 2019).

## 3. The four markets

| Market | Records | Schedule | Role in the project |
|---|---|---|---|
| **Iowa liquor wholesale, 2021–2025** (Iowa Data Hub) | ~15M invoice lines; ~2,000 stores; median 24 products per order day; 53% of gaps between a store's orders are exactly 7 days | None: one state-posted price per bottle per month; case packs | **Flagship.** Iowa is a control state for spirits, so stores buy through the state and purchases should be close to complete (to verify). Identifies ordering costs, hidden consumption and the demand response to posted price changes |
| **UCI Online Retail II** (UK gift wholesaler, Dec 2009–Dec 2011) | ~1.07M lines; ~5,900 registered buyers plus guests; median 15 products per invoice | Posted quantity tiers per product; a registered (trade) list and a guest list | The business-to-business menu. Posted prices change in only 2.3% of product-months; there is a catalogue repricing from September 2011 |
| **City of Austin purchase orders, 2021–2026** (open data 3ebq-e9iz) | 68,546 lines; 37,655 orders; 45 departments; 2,133 vendors | Legal thresholds at $3,000, $5,000 and $50,000 on open-market purchases; master contracts as an alternative channel | Notches set by law. Mostly analysed without the model; contract orders are a channel buyers choose, not a control group |
| **Amazon purchases, Open e-commerce 1.0** (Harvard Dataverse) | 1.81M purchases by ~5,000 US households, 2018–2022, with a 23-question survey (income, household size) | Pack sizes of the same product | Who can use bulk discounts; March 2020 stockpiling. Households also buy elsewhere, so consumption cannot be inferred here |

## 4. The model (combined architecture)

Core idea: **purchases are a compressed recording of consumption.** Every buyer has a hidden consumption signal (bottles sold off the shelf, goods used). The order log samples that signal only on order days and rounds it to orderable quantities. A schedule changes the sampling and rounding; only a change in the price level changes the signal itself. So consolidation and timing are changes in the recording; expansion is a change in the signal.

The model is a pipeline of six steps. Each step is trained, checked and **frozen** before the next, so no later step can absorb an earlier step's errors.

**Step 1: Schedule (menu learner).** From transaction prices alone, learn each product's posted schedule per month and price list: breakpoints, step sizes, and whether discounts apply to all units or only beyond the break. A differentiable step function sharpened during training into a readable price list; robust likelihood; breakpoints shared within product groups.
- Iowa: it should learn no steps (a built-in check).
- Amazon: a price-per-item curve over pack sizes.
Frozen before any buyer behaviour is fitted.

Austin's thresholds are compliance costs: they never appear in recorded prices, so the menu learner cannot find them. Austin gets a separate **bunching detector** on the distribution of purchase-order totals, which searches for piles and holes without being told the law and is then checked against $3k / $5k / $50k.

**Step 2: The optimal-buyer decoder for the whole trip, trained in simulation only.** Each week the buyer decides whether to place an order at all (paying a shared order cost K), which products to include (each line costs k_j), and how much of each. Inputs: the buyer's costs (order cost, line cost, holding cost, storage limit, stockout cost), current stock of each product, consumption rates, price expectations and any schedule (flat, tiered, packs). Output: the probability of each action, not a single optimal action.
- **Choice is stochastic by design.** Buyers have random decision shocks with scale σ (logit / random-utility shocks), so the policy is the soft (maximum-entropy) optimum and σ is a buyer parameter the encoder infers. Without σ, any order off the optimal plan would have zero likelihood. These probabilities are economic, not RL exploration noise: the maximum-entropy optimal policy equals the logit choice probabilities of a dynamic discrete-choice model (Rust), with temperature σ.
- **Single product: exact.** A soft dynamic programme on a stock grid is solved exactly at thousands of sampled parameter and schedule combinations. A network is trained (supervised) to reproduce those solutions, with smooth activations so gradients pass cleanly into Steps 3–4.
- **Whole basket: maximum-entropy RL.** Joint ordering across many products is too large for exact methods, so the basket policy is trained by maximum-entropy RL. It is trusted only where it matches the exact soft dynamic programme on small baskets (two or three products), where both can run.
- Before use, it must reproduce the theory on simulated buyers: square-root sizes, the switch to weekly ordering, products bundled into shared orders, piling at tier breaks.
- Buyers whose inferred parameters fall outside the range the decoder was trained on are flagged.
It never sees real data, and is frozen.

**Step 3: Buyer encoder (amortised inference).** Reads a buyer's full order history and outputs a distribution over:
- each product's consumption, restricted to a level, item seasonality and a few shocks shared across the buyer's basket. Week-to-week timing is the decoder's job, not consumption's: the data pin down consumption only at low frequency (purchases over months ≈ consumption over months), and a freely moving weekly path could explain any order pattern;
- starting stock, as a hidden variable, with a burn-in period;
- the buyer's own costs and σ, as interpretable numbers, not an embedding.
Architecture: attention over (product, week) entries; continuous-time handling of irregular dates. Stock = starting stock + orders − consumption. Explicit prior distributions for every hidden variable; the variational objective balances explaining the orders against those priors. Required check: whether materially different explanations (different starting stock, consumption and costs) fit the same orders equally well, and whether the counterfactual conclusions survive them.

**Step 4: Demand.** Consumption responds to the **posted** price level (never the paid unit price, which depends on the chosen quantity), with item seasonality and shared shocks:
log c_jt = μ + ε·log P̄_jt + s_j(month) + shocks.
ε is identified only from posted price changes. That only the price level, not the schedule's shape, moves consumption is an imposed restriction, and the decomposition in Step 6 is stated as conditional on it.

Steps 3 and 4 are trained together on real order logs through the frozen decoder (amortised variational inference). The data can move only the hidden consumption, starting stock, costs, σ and ε; it cannot change the economics in the decoder. **Scale:** purchase costs enter in dollars with a fixed coefficient, which anchors the scale of the other costs and σ through responses to posted price changes. Where that variation is thin, report cost ratios, not dollars.

**Known risk: price expectations.** The decoder assumes a model of how buyers expect prices to move. If real expectations differ, the encoder may push the unexplained spike-and-dip around price changes into consumption and bias ε. The myopic-buyer ablation and the model-free event studies around temporary cuts are the checks.

**Step 5: Measurement check.** Model-free estimates are made separately and serve as targets the model must reproduce: bunching at tier breaks and thresholds, event studies around posted price changes and temporary cuts, the order-size–gap slope (first looks: 0.38 Iowa, 0.13 Online Retail II), the square-root slope.

**Step 6: Economics, with one RL agent outside the model.**
- **Decomposition:** hold inferred consumption fixed and change the schedule → the change in purchases is repackaging; move consumption through ε → real demand.
- **Counterfactual schedules:** e.g. Iowa's flat price replaced by Online Retail II-style tiers; Amazon without pack discounts; Online Retail II's menu flattened.
- **Free-decoder gap:** an unconstrained neural decoder fitted for comparison. The gap is an upper bound on what inventory economics misses, since the free decoder also absorbs non-economic regularities (delivery days, accounting quirks).
- **RL agent, the fully optimising buyer:** solves each store's ordering problem under the inferred costs with no decision noise and full foresight. Its costs against the model's noisy buyers give **the value of fully optimised ordering under the inferred costs**, labelled model-dependent. It is not evidence that stores are inefficient: the costs were inferred assuming near-optimal behaviour, and the agent may use freedoms or information real stores lack.
- **Why the menu exists, tested directly (no agent):** under cost-based pricing, tier discounts should roughly equal the per-order handling savings; under screening, tier breaks should sit where the inferred buyer types separate. Both are checked against the inferred distribution of buyer costs on Online Retail II. Matching one pattern is evidence, not proof, of the seller's motive.

## 5. Research designs

| Design | Comparison | What it can show |
|---|---|---|
| Schedule ladder | One model across flat (Iowa), tiered (Online Retail II), pack (Amazon) and notched (Austin) schedules | Whether buyer costs and types generalise across institutions |
| Static vs dynamic | The same data through a static per-purchase choice model and through the dynamic model | How much ignoring stock overstates price response for business buyers |
| Fully optimised buyer | The model's buyers vs the RL agent | The value of fully optimised ordering under the inferred costs (model-dependent) |
| Why the menu exists | Tier discounts vs per-order savings; tier breaks vs where inferred buyer types separate | Evidence on cost-based pricing vs screening |
| Synthetic worlds | Estimators trained and tested where the truth is known | What simpler methods get wrong and by how much |
| Transfer | Iowa 2021–24 → 2025; Online Retail II year 1 → year 2; costs learned on Iowa applied to Online Retail II | Whether the estimated costs are stable structure |
| Natural experiments | Austin notches; Iowa temporary cuts; the 2011 repricing; March 2020; weeks where holidays break the weekly cycle (if they exist) | Model-free anchors |

Ablations, each read as an economic finding: fixed tiers instead of the learned menu; paid instead of posted prices; products ordered independently instead of jointly; myopic buyers (no price expectations); no buyer differences vs a finite mixture vs the encoder; encoder given recorded attributes only vs full order history.

## 6. Rules

- Two checks protect the headline claims: the model must recover known parameters from simulated data (90% intervals covering the truth in about 90% of simulated datasets), and placebos (fake thresholds at $4,000 and $10,000; fake price-change dates; schedules shuffled across months) must show nothing. Recovery data are generated by the **exact** solver, never by the trained decoder network, so the network's approximation error is part of what is tested. Recovery is also run on deliberately misspecified simulated worlds (wrong expectations, rule-of-thumb buyers), and the fitted model is checked by predicting held-out order histories. Everything else is a result to report, whichever way it falls.
- Every result carries a claim level: ESTABLISHED, CONSISTENT-WITH (a named alternative not ruled out), PROMISING, NOT ESTABLISHED, WITHDRAWN. No causal language for associations. Test boring explanations before interesting ones.
- The split into consolidation and expansion is an output of the model and must be labelled as model-dependent; no dataset observes consumption.
- Uncertainty: bootstrap over buyers, re-running every step.
- Hardware: one laptop GPU (RTX 4050, 6 GB). Designs must fit it.
- This is a student project built with AI assistance; explanations should make the reasoning learnable, not just the result.

## 7. Open facts to verify before building

- Whether Iowa stores buy all spirits through the state, and whether Iowa announces next month's prices in advance (this decides whether forward buying around price rises is possible).
- Which Austin thresholds were in force on which dates, what spending they apply to, the anti-splitting rules and the exemptions.
- How well Amazon pack families can be matched from product titles.
- Whether the combination of ideas in Section 4 is new: dynamic inventory estimation where inventory is observed exists (Aguirregabiria and coauthors on a retail chain; Bray and coauthors on a 73-store supplier), as do neural approximations of economic models. Norets (2012) on neural-network approximation in dynamic discrete-choice estimation is a starting point (cited from memory; check it). The novelty claim needs a literature search.

## TASK

### Build notes, 8 December 2026

The owner authorized the Phase 3 correction and then Phase 4. Phase 3 design version 3 passes on identified placebo families; its all-unit retail placebo is unidentified and all causal-use flags remain false. Independent buyer-fold menus and locally supported pre-activation contrasts replace the invalid zero-raw-mass interpretation of the original shuffled-menu diagnostic. Earlier designs remain preserved.

Phase 4 retains the agreed exact-reference, supervised single-product and whole-trip maximum-entropy RL architecture. The implemented decoder uses smooth neural economic warm starts with differentiable soft policy evaluation and improvement. Raw neural accuracy is reported separately from hybrid accuracy. Small-basket planning success does not establish that the scalable actor works on full market baskets. See `phase4_methods.md`, the generated `phase4_report.md`, and the frozen manifest for the actual supported domain. No real orders train this decoder; Phase 5 has not started.

[Replace with the task, for example: "Critique this architecture as a referee would: where is identification weakest?" or "Write the training code for Step 2" or "Propose a title and abstract."]

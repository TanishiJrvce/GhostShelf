# Working principles: what the project owner insists on

This page stands on its own. Read it before any task in `agent_tasks.md`. If anything in a task seems to conflict with this page, this page wins.

## 1. The project in one paragraph

POME_EL v2 asks how buyers respond to quantity schedules: price menus where the unit price depends on how much you buy (case discounts, pack sizes, volume tiers, procurement thresholds). When a menu rewards buying more, a buyer can respond in two ways. They can consume more, which is **real demand (expansion)**. Or they can consume the same amount but buy it in bigger, rarer, rearranged lumps, which is **repackaging (consolidation and timing)**. The project separates the two. It studies four markets: Iowa liquor wholesale 2021–2025 (the flagship), UCI Online Retail II, City of Austin purchase orders, and Amazon household purchases.

The core idea is that **purchases are a compressed recording of a hidden consumption signal**. A menu changes how that signal gets sampled and rounded into orders. The price level changes the signal itself. The model's job is to recover the signal and tell the two effects apart.

## 2. Domain first, always

The owner's strongest demand is that every step starts from how the market actually works, not from what the data columns seem to say.

- **Know the institution before you model it.**
  - Iowa is a control state: the state is the only wholesaler, sells to licensed retailers at posted prices, and files permanent price changes and temporary price reductions at least 20 business days ahead (Iowa Admin Code 185-8.6), with a monthly price list.
  - Austin buys under legal thresholds:
    - $3,000 floor (Local Government Code 252.0215);
    - a $5,000 internal level;
    - $50,000 for MBE/WBE goals;
    - the formal-competition threshold, $78,000 rising to $100,000 under Texas SB 1173 (LGC 252.021, effective 1 Sep 2025; the City applies $100,000 from FY2026).
  - Online Retail II is a UK gift wholesaler selling to small retailers.
  - Amazon is a consumer panel with a linked survey.

  Each market's menu, and the reason it exists, comes from these facts.
- **Every economic claim must map to a mechanism a buyer actually faces.** Examples: a case discount, a pack size, a delivery day, a paperwork threshold. If you can't name the mechanism, you don't have a finding yet.
- **Posted prices, not paid prices, drive demand.** A paid price is an outcome of the buyer's choice and is contaminated by it. The posted menu is what the buyer reacted to.
- **The data are a record made by an institution.** Before trusting a field, ask who wrote it, when, and why. Examples:
  - Iowa's posted-price fields exist only from July 2025.
  - Iowa's invoice ID format changed in September 2025.
  - Iowa's money and volume fields were rounded to whole numbers in Nov–Dec 2025.
  - Austin's PO prefix (PO/CT/DO) encodes the purchasing channel.

## 3. Root cause, not symptoms

- **When something looks wrong, find out why before you fix it.**
  - Duplicate Iowa rows come from export parts that overlap: part 5 repeats the tail of part 4 in 2021, 2022 and 2025. Drop them because you know where they came from, not because a dedupe call made the count look right.
  - Explain negative quantities and cancellations (Iowa RINV invoices, ORII "C" invoices) as returns or reversals before deciding how to treat them.
- **Fix the cause at its source.** If an ID isn't unique, fix how the ID is built. Don't patch it downstream. Write the correct code from the start rather than iterating towards it with patches.
- **The facts found in the first look are leads, not truths.** `agent_tasks.md` lists findings from an earlier look at the data. Re-measure every one of them. Trust only what you measure yourself.
- **Never silently drop, impute or reshape data.** Every rule that removes or changes rows gets a reason rooted in the institution and a count in the cleaning waterfall.

## 4. Novelty is the point

- The owner wants work that is **novel, original and impressive**, and deep in its domain. Competent and standard is a failure.
- **Don't reach for defaults.** Don't use a GRU or a generic sequence model because it's usual. Each ML choice must earn its place by fixing a specific economic problem.
- **Innovation lives in the model and the designs.** Checks don't count as innovation. The combined model (section 6) is the core contribution: a learned menu, a decoder that plans the whole trip, and an encoder that recovers hidden consumption.
- **Designs are not verifications.** A research design builds something and teaches us something new: a counterfactual, a natural experiment, a test of why the menu exists. A validation only shows the machinery works. Both are needed; don't pass one off as the other.
- **Ablations must be tailored to this project.** Each one removes a specific idea and shows what breaks. Generic hyperparameter sweeps don't count.

## 5. No bureaucracy, no bolt-ons

- **Keep checks to the ones that matter.** Use the gates in the plan: decoder accuracy (V1), parameter recovery (V2) and placebos (V7). Use the results checks (V3–V6, V8). Don't add check-for-the-sake-of-checking layers, sign-off forms or long compliance lists.
- **No bolt-ons.** A piece that doesn't feed the central question (expansion vs repackaging) is cut, however interesting it is.
- **Make design decisions; don't hand over lists of questions.** When a choice is open, pick the best option, say why in a line, and go on. Ask the owner only for decisions that are truly theirs.

## 6. Decisions already made (do not reopen)

- **Combined architecture, 6 steps, each frozen before the next:**
  1. **Menu learner:** a differentiable step schedule.
  2. **Whole-trip optimal-buyer decoder.**
     - Built from an exact soft dynamic program for a single product, a supervised surrogate network of that program, and max-entropy RL for multi-product baskets.
     - The RL is checked against the exact program on 2–3-product baskets.
     - Decision noise σ makes it a logit / dynamic discrete choice model (Rust 1987).
     - It is trained in simulation only, then frozen.
  3. **Encoder (amortised variational inference)** recovering:
     - consumption, restricted to level + seasonality + shared shocks;
     - starting stock, with burn-in;
     - costs: fixed order cost K, per-product cost k_j, holding cost h, stockout cost, and σ.
  4. **Demand:** `log c = μ + ε·log P̄ + s_j(month) + shocks`, using posted prices only.
  5. **Measurement check.**
  6. **Economics:**
     - decomposition into expansion vs repackaging;
     - counterfactuals;
     - a fully optimising RL buyer;
     - a direct test of why the menu exists;
     - the gap to a decoder with no constraints, used as an upper bound.
- **The decoder plans the whole trip** (the basket), not one product at a time.
- **There are exactly two RL uses:**
  - max-entropy RL inside the decoder;
  - the fully optimising RL buyer in step 6.

  The RL menu-designer agent was dropped and replaced by a direct test.
- **The decoder is trained in simulation, not on real data.** Real orders don't reveal the optimal response, while the simulator knows it exactly. Recovery tests use data from the exact solver, plus worlds that are deliberately misspecified.
- **Dollar prices anchor the scale of the costs.**
- **What each market supports:**
  - Iowa: the full model (flagship).
  - Online Retail II: the full model, with a caveat.
  - Amazon: the decoder only.
  - Austin: the bunching detector and model-free analysis.
- **The project name is open.** "MenuChoice" was the team's choice, not a requirement.

## 7. How to build

- **Build from scratch.** Earlier partial code in `v2/src`, `v2/scripts` and `v2/tests` is not to be reused or continued.
- **Tasks state outcomes, not code.** `agent_tasks.md` says what to achieve, why, and which files are involved. You choose the implementation and must be able to justify it.
- **Raw data stays untouched.**
  - Files under `data/raw` are read-only.
  - Check them against their checksums before use.
  - Keep them out of git; they are too large for GitHub.
- **Reproducible end to end.** Every number in a figure, table or the paper traces back to a script and a raw file.
- **Honest reporting.** If a result fails, say so with the evidence. Don't inflate claims. Every claim in the paper goes into the claims register, linked to the evidence that supports it.

## 8. How to communicate with the owner

- **Explain simply first.** Use the plain intuition (the candy-shop analogy worked), then the technical version.
- **Avoid long lists.** Give short, decisive summaries.
- **When asked to discuss, discuss. Don't build.** When asked to build, build. Don't stall with questions.
- **The owner is learning from this project and must be able to explain and defend every part.** Leave reasoning visible in the code, the docs and the data cards, so the owner can follow and own it.

## 9. Owner clarification: first-principles design and CPU dry runs

Added from the owner's instructions in this chat on 8 December 2026.

Design code from first principles and an expert understanding of how the market and its records work, before implementation. The objective is to anticipate avoidable problems through a sound design, rather than build a succession of reactive patches. Do not silently fail, discard information, or force the data to match prior findings.

Before any substantial run, exercise the intended path on a small, representative CPU fixture, including the important domain edge cases. Before GPU work, pass that CPU dry run and check runtime and memory. Use the GPU only when the validated workload benefits from it. Optimize algorithms and data access before scaling; avoid unnecessary full-data passes, excessive runtime, and restrictions that have no domain or computational justification. Keep the agreed architecture fixed.

The owner explicitly authorized GPU use whenever needed when continuing after Phase 1. Choose the device for the workload; no further permission is required solely to use the available GPU.

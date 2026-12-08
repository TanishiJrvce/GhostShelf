# MenuChoice

The code behind the MenuChoice design document. It covers phases 1–2 and the pilot, for Online Retail II only.

```
src/menuchoice/
  schema.py                  standard line format + validation
  adapters/online_retail.py  raw file -> cleaning waterfall (original rules) -> standard format
  versions.py                data versions A0 (original), A1 (main), A2
  categories.py              original keyword categories (ported unchanged)
  reduced_form.py            original L1, L2, S1, D2 tier decomposition; D2b holds the price list fixed
  menu.py                    pilot Stage 1: frozen six-tier step menu (free level per product-month-list)
  choice.py                  pilot Stage 2: whole-quantity choice likelihood, one price sensitivity a
  counterfactual.py          baseline-expenditure-preserving menu flattening
  simulate.py                known-truth simulation that re-runs both stages
  pilot.py                   pilot steps: fit, placebo, recovery, holdout, bootstrap
scripts/phase1_online_retail.py   phases 1-2 -> results/final_numbers_long.csv
scripts/pilot_online_retail.py    pilot, one stage per call -> results/pilot_<stage>.csv
tests/                            phase 1 gate, regression against the paper, pilot checks
```

Run from this folder:

```
python -m pytest -q -p no:faulthandler tests
python scripts/phase1_online_retail.py
python scripts/pilot_online_retail.py fit        # then placebo, recovery, holdout, bootstrap
```

## Pilot design notes

**How a is identified.** The pilot uses a within (Mundlak) design. For each product and price list:
- cost is split into its average over months and its month-to-month deviation;
- a multiplies only the deviation;
- the average gets its own coefficient.

So a is identified only by how quantity choices move when that product's menu changes between months. An earlier version let a absorb differences between products and guest pricing, and it failed the placebo (permuting monthly prices left a almost unchanged). That estimate is withdrawn.

**Optimizer.** The likelihood runs in float64 with SciPy's L-BFGS-B. In float32, rounding noise in a sum over about a million choices stopped the optimizer early. Each fit at a fixed a is strictly concave, and a test checks that different starting points reach the same optimum.

**Option set.** Every whole quantity up to the 99.5th percentile of training quantities is its own option. The tail beyond that runs to the 99.99th percentile and is summed by quadrature.

**Windows.** Import `menuchoice` before `torch`: loading pyarrow after torch can crash with an access violation.

Not built yet:
- adapters for Iowa, Austin and Amazon;
- the price-definition comparison (W1–W7);
- the buyer segments (T = 6, 10, 20);
- learned breakpoints and buyer types (these come after the pilot).

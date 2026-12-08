# Phase 0, Task 8: plan facts re-measured on the verified lines

Table: `plan_facts.csv` (fact, plan value, recomputed value, method, changed?). Script: `scripts/p0_t8_plan_facts.py` (16 s). Definitions are in the script header.

## What held

| Fact | Plan | Recomputed |
|---|---|---|
| Iowa products per order day (median) | 24 | 24 (mean 34.1) |
| Iowa gaps exactly 7 days / multiple of 7 | 53% / 68% | 54.1% / 69.1% |
| Iowa slope on previous-year usage | 0.38 | 0.365 |
| Iowa slope, previous-year usage instrumented by the year before | 0.48 | 0.457 |
| ORII products per invoice (median) | 15 | 15 (mean 25.1) |
| ORII slope on previous-year usage | 0.55 | 0.575 |
| Austin lines, orders, vendors | 68,546 / 37,655 / 2,133 | identical |

## What changed (each flagged for the plan doc)

1. **Same-period slope** is 0.449 on Iowa (plan 0.54) and 0.725 on ORII (plan 0.81). The ordering is the same (same-period above previous-year above or equal to the instrumented value), the levels are lower. My definition is explicit (average order size on usage within pairs active in both years, product fixed effects); the plan's earlier code is not available to compare. The point of the exhibit, that the same-period slope is inflated by the accounting identity, survives.
2. **Order-size slope on the gap to the next order** is 0.165 on Iowa (plan 0.38) and 0.05 on ORII (plan 0.13). The plan's first look was probably not within buyer-product pair; with pair fixed effects the slope is much flatter. This matters: it says a larger order is followed by only a slightly longer wait (elasticity 0.17, not near 1), so most of a larger order is *not* consolidation of a fixed stock. Read carefully: gaps in days and weekly joint ordering blur this; the model, not this slope, interprets it.
3. **ORII posted price changes in 6.6% of product-months (plan 2.3%).** My measure is the modal paid price on registered lines, which moves when the mix of tiers moves, i.e. it is contaminated by exactly the mix bias the project is about. So 6.6% is an upper bound; the true posted-price change rate needs the learned menu (Task 16). **Do not use 2.3% or 6.6% as the posted-change rate until then.**
4. **Iowa price rises by month.** The plan's claim ("rarer in Nov-Dec, 0.7-1.0%, than earlier, 1.3-2.2%") is only partly right. Rises are concentrated in the **first month of each quarter**: January 4.7%, April 3.1%, July 3.0%, October 2.1%, against 0.8-1.6% in other months (`plan_facts_iowa_rise_by_calendar_month.csv`). December is the lowest month (0.6%) but November (1.5%) is not unusually low, and the range across months is 0.6-4.7%. Quarterly clustering means suppliers' permanent changes follow a quarterly cycle (consistent with the 20-business-day filing rule; cause UNCONFIRMED). Design consequence: use quarter-start dummies as well as calendar-month seasonality when identifying epsilon.
5. **Austin departments:** 42, not 45.

Also noted: the instrumented slope sample (pairs active in 2022-24) gives 0.384 by OLS, so the sample change from adding the instrument moves the slope by only 0.02; the instrument itself moves it from 0.384 to 0.457 (a noise correction upwards).

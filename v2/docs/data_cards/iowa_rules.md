# Iowa: institutional rules and what the data say (Phase 0, Task 5)

All data numbers come from `scripts/p0_t5_iowa_rules_check.py` (output `results/p0/iowa_rules_*.csv`, `iowa_rules_findings.json`; the full run takes 10 s on the 12.9M verified lines, a 2023 CPU dry run takes 3 s).

> **Sourcing note.** My web search returns only summaries with redirect links, not the primary pages, and I could not open them (no network in the sandbox). So nothing below is marked CONFIRMED on primary text. "SUPPORTED" means a search summary of an iowa.gov page states it; "UNCONFIRMED" means I have no source. Pointers to the expected primary pages (from memory, not opened): Iowa Admin. Code 185-8.6, `https://www.legis.iowa.gov/docs/iac/rule/185.8.6.pdf`; Iowa Code 123.24, `https://www.legis.iowa.gov/docs/code/123.24.pdf`.

## 1. Must licensed stores buy all spirits through the state?

SUPPORTED (search summary of iowa.gov, Iowa Code 123.24 context): Iowa is a control state; the Alcoholic Beverages Division (ABD) is the sole wholesaler of spirits to Class "E" liquor licensees (off-premise retailers), who must buy their spirits from it. Exceptions (for example special orders, direct supplier sales to on-premise licences, cross-border purchases): UNCONFIRMED.
Consequence for the design: stores' purchases should be close to complete for their *spirits* (not wine or beer, which are not in this data).

## 2. How the store price is set

SUPPORTED (search summary): the price is the supplier's case cost plus a state markup (statute says up to 50%), possibly with split-case or container fees. UNCONFIRMED: exact rounding rule, split-case charge, any quantity discount or minimum order.
**Data:** the markup is visible from July 2025: retail / cost is exactly 1.5 on 69.6% of lines and has median 1.5 (`iowa_findings.json`).
**Data on quantity discounts:** within an item and day the paid price per bottle is one number (up to cent rounding) on **99.97%** of the 1,528,253 item-days with two or more lines (418 exceptions). Restricting to full-case lines changes nothing (99.98%), so there is **no quantity discount**. Partial-case lines are not systematically dearer: in the 325 exceptions with both kinds, the partial/full price ratio has median 1.0 and only 18% of them are dearer, so no split-case charge shows up either.

## 3. When price changes and temporary cuts take effect and how long cuts last

SUPPORTED (search summary of rule 185-8.6, and stated by the project owner): permanent price changes (8.6(1)) and temporary price reductions (8.6(2), not available to special-order or highly allocated items) must be filed at least **20 business days** before they take effect. The division sets the effective date of temporary reductions.
**Data:** 5,031 price changes in the data. They fall on the 1st-3rd of the month in 59% (day 1: 1,453; day 3: 772; day 2: 755), so the price list changes monthly at the month boundary; the changes on days 2-3 are first sightings, since a product may not sell on the 1st. Mondays dominate the weekday counts because month starts are over-represented. 71% of changes are rises.
**Temporary cuts are visible:** 507 episodes where an item's price falls and then returns to the earlier price (177 in 2021, 77 in 2022, 77 in 2023, 126 in 2024, 50 in 2025). Median length 32 days (quartiles 30 and 60; 90th percentile 92), i.e. one month for the most part, sometimes two or three. Median depth 14%, with 10% of episodes deeper than 33%. 200 of the 507 start on the 1st. Rounding in Nov-Dec 2025 hides the end of the later episodes, so the 2025 count is a lower bound.

## 4. Do stores see upcoming prices in advance?

**UNCONFIRMED.** The filing rule gives suppliers and the division 20 business days of notice; whether the division publishes next month's price list to stores before it applies is not established. Until it is, forward buying around price rises cannot be ruled out and cannot be assumed. Design consequence (already in the plan): the model carries a price-expectation block; the myopic-buyer ablation and the event studies around temporary cuts are the checks. *Open item for the owner: check the ABD site for the date the monthly price list is published.*

## 5. Ordering and delivery

SUPPORTED (a single search summary; low confidence): orders are placed through the ABD online portal and delivered from the Ankeny warehouse on weekdays on fixed routes. A cut-off time on the route's delivery day was stated by the summary; UNCONFIRMED. Minimum order size: UNCONFIRMED.
**Data:**
- Weekly cycle: **54.0%** of gaps between a store's order days are exactly 7 days and **69.1%** are multiples of 7 (375,291 store-days, de-duplicated). 4.6% are 1-2 days.
- Stores keep a weekday: the median store-year puts 86% of its order days on its most common weekday, and 67% of store-years put at least 80% there.
- The median store has 37 order days a year, not 52: many stores skip weeks, which is itself informative for the order-cost parameters.
- **Weekend dates (the surprise from Task 2):** 225 weekend dates, 2.8% of rows. They are *not* thin side orders: median weekend store-day has 23 lines versus 24 on a weekday, and only 12% of weekend store-days have the same store ordering on a weekday within three days. The big weekend dates look like whole operating days that have slipped onto the weekend: Saturday 2021-06-05 has 10,295 rows from 288 stores while Sunday 2021-06-06 has 50 rows; Sunday 2023-01-08 has 6,901 rows from 222 stores while Saturday 2023-01-07 has 0 (`iowa_rules_weekend_context.csv`). So `ordered_on` is occasionally mislabelled by a day or two for a whole day's batch, or the division delivered or invoiced on those weekend days. Cause UNCONFIRMED. Consequence: order *dates* are right to about a day on those days, and gaps should be read in order occasions as well as days (this is why the plan counts gaps in order cycles).

## 6. The 2025 system change and late-2025 rounding

**Data (not in any source I found):**
- Sep 2025: invoice id changes from `INV-` plus 11 digits (one id per line) to `INV-` plus up to 7 digits (one id per order, about 34 lines, 1.55 invoices per store-day). Store ids carry over (95.7% overlap).
- From 1 Jul 2025: `state_bottle_cost` and `state_bottle_retail` are filled in.
- Nov-Dec 2025: money and volume fields are whole numbers on 100% of rows. That rounding is an export or system artifact. Whether it is known or fixed since: UNCONFIRMED.

## Facts the analysis can rely on

1. One price per item per day, whatever the quantity or case: no quantity schedule in Iowa. (99.97% of item-days; checked with full-case-only lines too.)
2. Prices change on the month boundary, and temporary cuts are real, visible spells, mostly one month long.
3. Stores order on a fixed weekday, weekly or every few weeks; 54% of gaps are exactly 7 days.
4. Returns carry a negative quantity and an RINV invoice, no link to the sale; export part 5 repeats part 4 in 2021, 2022 and 2025 (removed in Task 3).
5. Posted price fields exist only from Jul 2025. Before then the paid price per bottle is the posted state price.

## Facts still uncertain

1. Whether stores see the next month's prices before they apply (decides if forward buying is possible).
2. Completeness of purchases through the state and its exceptions.
3. Exact markup/rounding rules and any split-case fee (the data show none).
4. Why some order dates fall on weekends and why whole days slip.
5. Delivery cut-off times and minimum orders.
6. Whether the Nov-Dec 2025 rounding was corrected after the extract (the extract is the only version we have).

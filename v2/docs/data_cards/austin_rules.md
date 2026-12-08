# Austin purchasing rules: dated thresholds, sources, and what the data show

Phase 0, Task 4. Written 8 Dec 2026. Counts come from `scripts/p0_t4_austin_counts.py`
(output `results/p0/austin_threshold_counts.csv`). The block between the GENERATED markers below is
written by that script; no count in this page is typed by hand.

> [!WARNING]
> **Source quality.** The web-search tool used for this task returns summaries with redirect links and
> no section anchors, and the sandbox cannot fetch statute or City pages directly. A fact is marked
> **CONFIRMED (secondary)** when several independent outlets agree (named by domain only), and
> **UNCONFIRMED** when I could not find it stated in a source. No row has been verified against the
> primary text (statutes.capitol.texas.gov, library.municode.com, austintexas.gov). Before any
> estimate uses a threshold date, someone should open the primary page listed in the last column and
> tick it off. In particular the **$78,000 City figure is UNCONFIRMED**: the searches did not find it
> in any source (one returned unrelated figures such as $58,000 and $43,000, which I do not trust).

## 1. Dated threshold table (Jan 2021 to Oct 2026)

| Threshold | Value and dates | What authorised it | Status | Primary source to check |
|---|---|---|---|---|
| Single-quote / small-purchase ceiling | Up to $3,000 (City band: "single quote or p-card"; $3,000.01+ needs more). No change found 2021-2026. | City purchasing procedure; state floor for HUB contact is the same $3,000 (LGC 252.0215) | CONFIRMED (secondary: austintexas.gov, tml.org). Date of first adoption UNCONFIRMED | austintexas.gov Purchasing Office "Purchasing thresholds"/"How to buy" page; LGC 252.0215 |
| Three informal quotes | $3,000.01 to $5,000; at least 2 certified MBE/WBE firms asked | City procedure | CONFIRMED (secondary: austintexas.gov). Effective date UNCONFIRMED | Same City page |
| $5,000 | Upper end of three-quote band; above it central approval / informal competition | City procedure | CONFIRMED (secondary). Effective date UNCONFIRMED | Same City page |
| HUB / local-vendor outreach (state) | Contact at least 2 HUBs on rotation for expenditures over $3,000 and up to $50,000 until 31 Aug 2025; up to $100,000 from 1 Sep 2025 | LGC 252.0215; range raised by Texas SB 1173 (89th Leg., 2025) | CONFIRMED (secondary: tml.org, legiscan.com, texas.gov) | LGC 252.0215; SB 1173 enrolled text |
| State formal-competition threshold | $50,000 until 31 Aug 2025; more than $100,000 from 1 Sep 2025 | LGC 252.021 as amended by SB 1173, effective 1 Sep 2025 | CONFIRMED (secondary: tml.org, legiscan.com, randlelawoffice.com, cappetsolutions.com) | LGC 252.021; SB 1173 section amending it, effective date clause |
| City formal-competition / Council-approval threshold | Brief says $78,000, "going to $100,000 in FY2026". Not found in any source. | Austin is a home-rule city; LGC 252.002 lets the charter control unless Council elects state law | **UNCONFIRMED** ($78,000, its start date, and whether the City moved to $100,000 on 1 Sep 2025 or 1 Oct 2025 (FY2026)) | austintexas.gov purchasing training deck; City Code Chapter 9-2; Council RCA that adopted the change |
| MBE/WBE subcontracting-goal trigger | $50,000 estimated contract value | City Code Chapter 2-9 (2-9A construction and professional services, 2-9B/2-9C/2-9D for goods and services) administered by SMBR | Value $50,000 CONFIRMED (secondary: austintexas.gov). Which sub-chapter and any 2021-2026 change UNCONFIRMED | City Code 2-9B to 2-9D; SMBR program rules |
| P-card single transaction | $3,000 | City ProCard procedure | UNCONFIRMED (one weak source; secondary only) | City ProCard manual |

Natural experiments in the window: only one change is confirmed: the **state** threshold on 1 Sep 2025
(FY2025, 1 month before FY2026). Whether Austin's own band moved on the same date is open
(see the UNCONFIRMED row).

## 2. The six answers

1. **Values, dates, authority.** See table. Confirmed: the $3,000 and $5,000 City bands (no change
   found), the state $50,000 to $100,000 change on 1 Sep 2025 under SB 1173 (amending LGC 252.021 and
   252.0215). Open: Austin's own $78,000 and its move to $100,000.
2. **What a threshold applies to.** State law (LGC 252.021) is written on the *contract* "requiring
   an expenditure of more than $X from one or more municipal funds", i.e. the expected value of the
   procurement, not a line and not a period total. The City bands are described per purchase/contract
   value; whether the City aggregates across a requisition or a year is UNCONFIRMED (no source stated it).
   The MBE/WBE trigger is the estimated contract value. In this data the matching unit is therefore
   the order (a PO, contract, or delivery order document), which is what the counts below use.
3. **Anti-splitting.** Secondary sources describe "component purchasing" as prohibited by the state
   and City (and that the P-card rules forbid splitting a purchase across transactions or cards). Exact
   wording and section numbers are UNCONFIRMED (the state offence is generally cited to LGC 252.001 et seq.
   and Penal Code ch. 39/ Local Gov't Code 252.062; I could not verify the citations).
   The aggregate-over-time reading (e.g. a 12-month need) appears in secondary summaries only.
4. **Exemptions.** LGC 252.022 lists the statutory exemptions (public calamity, public health or
   safety, unforeseen damage, personal/professional services governed separately, sole source and
   others). CONFIRMED (secondary: chapmannegrete.com, tmlirp.org); exact list not checked clause by clause.
   City exemptions (e.g., interlocal, sole source, emergency) are UNCONFIRMED.
5. **Master agreements and delivery orders.** Secondary sources say a Master Agreement is a
   long-term contract with baseline price and terms and no guaranteed volume, and departments issue
   delivery orders against it. The competitive threshold is applied when the master agreement is
   solicited, on its expected value; whether each delivery order is checked against the $3,000 / $5,000
   bands is UNCONFIRMED. The data suggest not (section 3).
6. **Procurement cards.** City P-card single-transaction limit believed to be $3,000 with a monthly
   cap (UNCONFIRMED). **Card purchases do not appear to be in the data**: the file has only the
   channels PO, CT, CTM, DO, DOM and DOK, each tied to a purchase-order or master-agreement document, and
   a card transaction is paid without a PO. So very small purchases (the $3,000-and-under single-quote
   range) are partly missing. The data cannot say how much, so any model of the $3,000 notch applies to
   what reaches a PO or delivery order, not to all small buying.

## 3. Counts against the thresholds

Method: order total = sum of line `amount` per `order_id`; bands are "up to $X" so exactly $X is on the
low side; bins are right-closed; Austin fiscal year 1 Oct to 30 Sep, named by its end year. Bins are
$100 within +-$1,500 for $3,000 and $5,000, and 1% of the threshold within +-25% for $50,000,
$78,000 and $100,000. The full bin-level table is in the CSV (one row per threshold, FY, channel, bin).
Description only, not a bunching estimate. FY2027 holds October 2026 only. The data run to 30 Oct 2026,
later than this page's date; I report them as they are and did not check why.

<!-- GENERATED:BEGIN -->

Orders: 37,655 (from 68,546 lines). Orders with mixed channel/date/buyer: 0. Lines flagged exact-repeat kept: 10. Non-positive line amounts: 0. Order dates 2021-01-04 to 2026-10-30.


**Orders per fiscal year and channel**

| fy | CT | CTM | DO | DOK | DOM | PO | ALL |
|---|---|---|---|---|---|---|---|
| FY2021 | 308 | 45 | 3,051 | 0 | 591 | 763 | 4,758 |
| FY2022 | 389 | 47 | 4,055 | 0 | 717 | 971 | 6,179 |
| FY2023 | 364 | 53 | 4,182 | 0 | 551 | 780 | 5,930 |
| FY2024 | 305 | 27 | 5,139 | 5 | 561 | 451 | 6,488 |
| FY2025 | 292 | 42 | 4,797 | 2 | 473 | 384 | 5,990 |
| FY2026 | 221 | 37 | 6,135 | 0 | 594 | 369 | 7,356 |
| FY2027 | 10 | 2 | 838 | 0 | 69 | 35 | 954 |

**Order-size distribution by fiscal year**

| fy | orders | share_le_3000 | share_le_5000 | share_gt_50000 | share_gt_100000 | median_total |
|---|---|---|---|---|---|---|
| FY2021 | 4,758 | 0.467 | 0.599 | 0.091 | 0.054 | 3431.0 |
| FY2022 | 6,179 | 0.414 | 0.531 | 0.126 | 0.078 | 4530.0 |
| FY2023 | 5,930 | 0.402 | 0.509 | 0.142 | 0.087 | 4866.0 |
| FY2024 | 6,488 | 0.387 | 0.491 | 0.143 | 0.091 | 5251.0 |
| FY2025 | 5,990 | 0.39 | 0.492 | 0.137 | 0.087 | 5175.0 |
| FY2026 | 7,356 | 0.458 | 0.556 | 0.12 | 0.069 | 3772.0 |
| FY2027 | 954 | 0.376 | 0.478 | 0.209 | 0.128 | 6143.0 |

**Order totals by channel (all years)**

| channel | orders | min_total | p50 | p99 | max_total | share_gt_5000 | share_gt_3000 |
|---|---|---|---|---|---|---|---|
| CT | 1,889 | 0.01 | 14000.0 | 707746.0 | 18991921.05 | 0.97 | 0.99 |
| CTM | 253 | 34.59 | 11310.0 | 83804.0 | 1602980.08 | 0.77 | 0.89 |
| DO | 28,197 | 0.03 | 4386.0 | 711347.0 | 49930563.06 | 0.47 | 0.58 |
| DOK | 7 | 3392.94 | 116945.0 | 382160.0 | 386048.2 | 0.86 | 1.0 |
| DOM | 3,556 | 18.0 | 14076.0 | 2069012.0 | 10003100.0 | 0.72 | 0.82 |
| PO | 3,753 | 0.01 | 1570.0 | 4950.0 | 5000.0 | 0.0 | 0.18 |

**PO channel by fiscal year: ceiling check**

| fy | po_orders | po_max | po_gt_5000 |
|---|---|---|---|
| FY2021 | 763 | 4999.99 | 0 |
| FY2022 | 971 | 4994.01 | 0 |
| FY2023 | 780 | 5000.0 | 0 |
| FY2024 | 451 | 5000.0 | 0 |
| FY2025 | 384 | 5000.0 | 0 |
| FY2026 | 369 | 5000.0 | 0 |
| FY2027 | 35 | 4957.0 | 0 |

**$3,000: orders in the 5 bins just below vs just above** (bin width $100; `next_below` = the 5 bins beneath those; ALL channels)

| fy | near_below | near_above | next_below | below_over_above | near_over_next_below | exactly_T |
|---|---|---|---|---|---|---|
| FY2021 | 254 | 195 | 217 | 1.3 | 1.17 | 1 |
| FY2022 | 332 | 179 | 271 | 1.85 | 1.23 | 6 |
| FY2023 | 293 | 178 | 244 | 1.65 | 1.2 | 8 |
| FY2024 | 278 | 171 | 245 | 1.63 | 1.13 | 1 |
| FY2025 | 253 | 176 | 241 | 1.44 | 1.05 | 4 |
| FY2026 | 262 | 185 | 275 | 1.42 | 0.95 | 13 |
| FY2027 | 27 | 21 | 25 | 1.29 | 1.08 | 9 |

By channel (only fy/channel cells with an order in the window), $3,000:

| fy | channel | near_below | near_above | next_below | below_over_above | near_over_next_below | exactly_T |
|---|---|---|---|---|---|---|---|
| FY2021 | CT | 1 | 2 | 0 | 0.5 |  | 0 |
| FY2021 | CTM | 0 | 1 | 0 | 0.0 |  | 0 |
| FY2021 | DO | 144 | 124 | 143 | 1.16 | 1.01 | 0 |
| FY2021 | DOM | 30 | 31 | 12 | 0.97 | 2.5 | 0 |
| FY2021 | PO | 79 | 37 | 62 | 2.14 | 1.27 | 1 |
| FY2022 | CT | 1 | 0 | 1 |  | 1.0 | 0 |
| FY2022 | CTM | 0 | 1 | 0 | 0.0 |  | 0 |
| FY2022 | DO | 171 | 122 | 153 | 1.4 | 1.12 | 3 |
| FY2022 | DOM | 30 | 23 | 20 | 1.3 | 1.5 | 1 |
| FY2022 | PO | 130 | 33 | 97 | 3.94 | 1.34 | 2 |
| FY2023 | CT | 2 | 0 | 1 |  | 2.0 | 0 |
| FY2023 | CTM | 1 | 1 | 0 | 1.0 |  | 0 |
| FY2023 | DO | 180 | 141 | 163 | 1.28 | 1.1 | 2 |
| FY2023 | DOM | 2 | 10 | 7 | 0.2 | 0.29 | 0 |
| FY2023 | PO | 108 | 26 | 73 | 4.15 | 1.48 | 6 |
| FY2024 | DO | 198 | 136 | 185 | 1.46 | 1.07 | 1 |
| FY2024 | DOK | 0 | 1 | 0 | 0.0 |  | 0 |
| FY2024 | DOM | 11 | 12 | 11 | 0.92 | 1.0 | 0 |
| FY2024 | PO | 69 | 22 | 47 | 3.14 | 1.47 | 0 |
| FY2025 | DO | 182 | 142 | 181 | 1.28 | 1.01 | 2 |
| FY2025 | DOM | 14 | 8 | 9 | 1.75 | 1.56 | 0 |
| FY2025 | PO | 57 | 26 | 51 | 2.19 | 1.12 | 2 |
| FY2026 | CTM | 0 | 2 | 0 | 0.0 |  | 0 |
| FY2026 | DO | 197 | 160 | 223 | 1.23 | 0.88 | 8 |
| FY2026 | DOM | 10 | 7 | 6 | 1.43 | 1.67 | 1 |
| FY2026 | PO | 55 | 16 | 46 | 3.44 | 1.2 | 4 |
| FY2027 | DO | 24 | 17 | 19 | 1.41 | 1.26 | 9 |
| FY2027 | DOM | 1 | 1 | 2 | 1.0 | 0.5 | 0 |
| FY2027 | PO | 2 | 3 | 4 | 0.67 | 0.5 | 0 |

**$5,000: orders in the 5 bins just below vs just above** (bin width $100; `next_below` = the 5 bins beneath those; ALL channels)

| fy | near_below | near_above | next_below | below_over_above | near_over_next_below | exactly_T |
|---|---|---|---|---|---|---|
| FY2021 | 135 | 90 | 161 | 1.5 | 0.84 | 0 |
| FY2022 | 192 | 119 | 148 | 1.61 | 1.3 | 5 |
| FY2023 | 179 | 106 | 143 | 1.69 | 1.25 | 6 |
| FY2024 | 180 | 119 | 149 | 1.51 | 1.21 | 5 |
| FY2025 | 144 | 130 | 128 | 1.11 | 1.12 | 6 |
| FY2026 | 155 | 134 | 158 | 1.16 | 0.98 | 10 |
| FY2027 | 33 | 6 | 26 | 5.5 | 1.27 | 18 |

By channel (only fy/channel cells with an order in the window), $5,000:

| fy | channel | near_below | near_above | next_below | below_over_above | near_over_next_below | exactly_T |
|---|---|---|---|---|---|---|---|
| FY2021 | CT | 1 | 7 | 5 | 0.14 | 0.2 | 0 |
| FY2021 | CTM | 3 | 0 | 0 |  |  | 0 |
| FY2021 | DO | 81 | 66 | 80 | 1.23 | 1.01 | 0 |
| FY2021 | DOM | 31 | 17 | 45 | 1.82 | 0.69 | 0 |
| FY2021 | PO | 19 | 0 | 31 |  | 0.61 | 0 |
| FY2022 | CT | 6 | 22 | 0 | 0.27 |  | 1 |
| FY2022 | CTM | 1 | 0 | 1 |  | 1.0 | 0 |
| FY2022 | DO | 135 | 80 | 97 | 1.69 | 1.39 | 4 |
| FY2022 | DOM | 12 | 17 | 20 | 0.71 | 0.6 | 0 |
| FY2022 | PO | 38 | 0 | 30 |  | 1.27 | 0 |
| FY2023 | CT | 4 | 17 | 0 | 0.24 |  | 0 |
| FY2023 | CTM | 2 | 1 | 1 | 2.0 | 2.0 | 0 |
| FY2023 | DO | 122 | 80 | 105 | 1.52 | 1.16 | 1 |
| FY2023 | DOM | 13 | 8 | 6 | 1.62 | 2.17 | 0 |
| FY2023 | PO | 38 | 0 | 31 |  | 1.23 | 5 |
| FY2024 | CT | 5 | 12 | 1 | 0.42 | 5.0 | 1 |
| FY2024 | CTM | 1 | 0 | 1 |  | 1.0 | 0 |
| FY2024 | DO | 138 | 99 | 118 | 1.39 | 1.17 | 2 |
| FY2024 | DOM | 12 | 8 | 7 | 1.5 | 1.71 | 0 |
| FY2024 | PO | 24 | 0 | 22 |  | 1.09 | 2 |
| FY2025 | CT | 3 | 10 | 0 | 0.3 |  | 0 |
| FY2025 | CTM | 2 | 4 | 3 | 0.5 | 0.67 | 1 |
| FY2025 | DO | 100 | 102 | 97 | 0.98 | 1.03 | 4 |
| FY2025 | DOM | 16 | 14 | 5 | 1.14 | 3.2 | 0 |
| FY2025 | PO | 23 | 0 | 23 |  | 1.0 | 1 |
| FY2026 | CT | 2 | 12 | 1 | 0.17 | 2.0 | 0 |
| FY2026 | CTM | 1 | 1 | 0 | 1.0 |  | 0 |
| FY2026 | DO | 118 | 107 | 122 | 1.1 | 0.97 | 7 |
| FY2026 | DOM | 13 | 14 | 12 | 0.93 | 1.08 | 1 |
| FY2026 | PO | 21 | 0 | 23 |  | 0.91 | 2 |
| FY2027 | DO | 26 | 4 | 21 | 6.5 | 1.24 | 16 |
| FY2027 | DOM | 2 | 2 | 4 | 1.0 | 0.5 | 2 |
| FY2027 | PO | 5 | 0 | 1 |  | 5.0 | 0 |

**$50,000: orders in the 5 bins just below vs just above** (bin width $500; `next_below` = the 5 bins beneath those; ALL channels)

| fy | near_below | near_above | next_below | below_over_above | near_over_next_below | exactly_T |
|---|---|---|---|---|---|---|
| FY2021 | 23 | 19 | 25 | 1.21 | 0.92 | 1 |
| FY2022 | 45 | 24 | 37 | 1.88 | 1.22 | 3 |
| FY2023 | 49 | 28 | 39 | 1.75 | 1.26 | 2 |
| FY2024 | 35 | 23 | 43 | 1.52 | 0.81 | 5 |
| FY2025 | 47 | 36 | 37 | 1.31 | 1.27 | 8 |
| FY2026 | 42 | 34 | 42 | 1.24 | 1.0 | 13 |
| FY2027 | 10 | 3 | 4 | 3.33 | 2.5 | 8 |

By channel (only fy/channel cells with an order in the window), $50,000:

| fy | channel | near_below | near_above | next_below | below_over_above | near_over_next_below | exactly_T |
|---|---|---|---|---|---|---|---|
| FY2021 | CT | 4 | 2 | 7 | 2.0 | 0.57 | 0 |
| FY2021 | DO | 15 | 15 | 15 | 1.0 | 1.0 | 0 |
| FY2021 | DOM | 4 | 2 | 3 | 2.0 | 1.33 | 1 |
| FY2022 | CT | 9 | 0 | 6 |  | 1.5 | 0 |
| FY2022 | CTM | 1 | 0 | 0 |  |  | 0 |
| FY2022 | DO | 26 | 18 | 21 | 1.44 | 1.24 | 3 |
| FY2022 | DOM | 9 | 6 | 10 | 1.5 | 0.9 | 0 |
| FY2023 | CT | 9 | 1 | 7 | 9.0 | 1.29 | 0 |
| FY2023 | DO | 33 | 20 | 22 | 1.65 | 1.5 | 2 |
| FY2023 | DOM | 7 | 7 | 9 | 1.0 | 0.78 | 0 |
| FY2024 | CT | 6 | 3 | 10 | 2.0 | 0.6 | 0 |
| FY2024 | DO | 25 | 19 | 29 | 1.32 | 0.86 | 4 |
| FY2024 | DOM | 4 | 1 | 4 | 4.0 | 1.0 | 1 |
| FY2025 | CT | 6 | 2 | 5 | 3.0 | 1.2 | 1 |
| FY2025 | DO | 38 | 31 | 28 | 1.23 | 1.36 | 6 |
| FY2025 | DOM | 3 | 3 | 3 | 1.0 | 1.0 | 1 |
| FY2026 | CT | 8 | 3 | 8 | 2.67 | 1.0 | 1 |
| FY2026 | CTM | 1 | 0 | 1 |  | 1.0 | 0 |
| FY2026 | DO | 25 | 24 | 28 | 1.04 | 0.89 | 9 |
| FY2026 | DOM | 8 | 7 | 5 | 1.14 | 1.6 | 3 |
| FY2027 | DO | 10 | 2 | 3 | 5.0 | 3.33 | 8 |
| FY2027 | DOM | 0 | 1 | 1 | 0.0 | 0.0 | 0 |

**$78,000: orders in the 5 bins just below vs just above** (bin width $780; `next_below` = the 5 bins beneath those; ALL channels)

| fy | near_below | near_above | next_below | below_over_above | near_over_next_below | exactly_T |
|---|---|---|---|---|---|---|
| FY2021 | 11 | 15 | 10 | 0.73 | 1.1 | 0 |
| FY2022 | 20 | 19 | 18 | 1.05 | 1.11 | 0 |
| FY2023 | 26 | 24 | 24 | 1.08 | 1.08 | 0 |
| FY2024 | 14 | 21 | 26 | 0.67 | 0.54 | 0 |
| FY2025 | 27 | 14 | 23 | 1.93 | 1.17 | 0 |
| FY2026 | 26 | 18 | 25 | 1.44 | 1.04 | 0 |
| FY2027 | 7 | 8 | 3 | 0.88 | 2.33 | 0 |

By channel (only fy/channel cells with an order in the window), $78,000:

| fy | channel | near_below | near_above | next_below | below_over_above | near_over_next_below | exactly_T |
|---|---|---|---|---|---|---|---|
| FY2021 | CT | 1 | 0 | 0 |  |  | 0 |
| FY2021 | DO | 8 | 14 | 8 | 0.57 | 1.0 | 0 |
| FY2021 | DOM | 2 | 1 | 2 | 2.0 | 1.0 | 0 |
| FY2022 | CTM | 0 | 1 | 0 | 0.0 |  | 0 |
| FY2022 | DO | 18 | 15 | 11 | 1.2 | 1.64 | 0 |
| FY2022 | DOM | 2 | 3 | 6 | 0.67 | 0.33 | 0 |
| FY2023 | DO | 21 | 17 | 19 | 1.24 | 1.11 | 0 |
| FY2023 | DOM | 5 | 7 | 4 | 0.71 | 1.25 | 0 |
| FY2024 | DO | 10 | 21 | 17 | 0.48 | 0.59 | 0 |
| FY2024 | DOM | 4 | 0 | 5 |  | 0.8 | 0 |
| FY2025 | CT | 2 | 0 | 3 |  | 0.67 | 0 |
| FY2025 | DO | 24 | 13 | 19 | 1.85 | 1.26 | 0 |
| FY2025 | DOM | 1 | 1 | 1 | 1.0 | 1.0 | 0 |
| FY2026 | CT | 3 | 0 | 0 |  |  | 0 |
| FY2026 | CTM | 1 | 0 | 0 |  |  | 0 |
| FY2026 | DO | 19 | 18 | 20 | 1.06 | 0.95 | 0 |
| FY2026 | DOM | 3 | 0 | 5 |  | 0.6 | 0 |
| FY2027 | CT | 0 | 1 | 0 | 0.0 |  | 0 |
| FY2027 | DO | 7 | 7 | 3 | 1.0 | 2.33 | 0 |

**$100,000: orders in the 5 bins just below vs just above** (bin width $1,000; `next_below` = the 5 bins beneath those; ALL channels)

| fy | near_below | near_above | next_below | below_over_above | near_over_next_below | exactly_T |
|---|---|---|---|---|---|---|
| FY2021 | 7 | 12 | 12 | 0.58 | 0.58 | 2 |
| FY2022 | 19 | 12 | 21 | 1.58 | 0.9 | 3 |
| FY2023 | 24 | 13 | 27 | 1.85 | 0.89 | 1 |
| FY2024 | 28 | 21 | 19 | 1.33 | 1.47 | 6 |
| FY2025 | 23 | 19 | 21 | 1.21 | 1.1 | 3 |
| FY2026 | 28 | 11 | 19 | 2.55 | 1.47 | 4 |
| FY2027 | 6 | 2 | 4 | 3.0 | 1.5 | 4 |

By channel (only fy/channel cells with an order in the window), $100,000:

| fy | channel | near_below | near_above | next_below | below_over_above | near_over_next_below | exactly_T |
|---|---|---|---|---|---|---|---|
| FY2021 | DO | 7 | 8 | 6 | 0.88 | 1.17 | 2 |
| FY2021 | DOM | 0 | 4 | 4 | 0.0 | 0.0 | 0 |
| FY2022 | CT | 1 | 1 | 3 | 1.0 | 0.33 | 0 |
| FY2022 | DO | 15 | 10 | 15 | 1.5 | 1.0 | 3 |
| FY2022 | DOM | 3 | 1 | 3 | 3.0 | 1.0 | 0 |
| FY2023 | DO | 21 | 9 | 16 | 2.33 | 1.31 | 1 |
| FY2023 | DOM | 3 | 4 | 10 | 0.75 | 0.3 | 0 |
| FY2024 | CT | 0 | 1 | 0 | 0.0 |  | 0 |
| FY2024 | DO | 26 | 18 | 12 | 1.44 | 2.17 | 6 |
| FY2024 | DOM | 2 | 2 | 7 | 1.0 | 0.29 | 0 |
| FY2025 | CT | 2 | 0 | 0 |  |  | 0 |
| FY2025 | DO | 20 | 15 | 18 | 1.33 | 1.11 | 3 |
| FY2025 | DOM | 1 | 4 | 3 | 0.25 | 0.33 | 0 |
| FY2026 | CT | 1 | 0 | 0 |  |  | 1 |
| FY2026 | DO | 20 | 9 | 19 | 2.22 | 1.05 | 1 |
| FY2026 | DOM | 7 | 2 | 0 | 3.5 |  | 2 |
| FY2027 | DO | 6 | 2 | 3 | 3.0 | 2.0 | 4 |

<!-- GENERATED:END -->

## 4. What the counts show (plain language)

- **The PO channel is a "$5,000 and under" channel.** No PO order in any fiscal year exceeds $5,000,
  and a few sit exactly at $5,000 (see the ceiling table). So the $5,000 line is enforced by routing:
  bigger needs leave the PO channel. Above $5,000 there are no PO orders to count, so the $5,000 piles
  are in the CT/DO/DOM channels, where they are mild.
- **There is a pile just under $3,000 in the PO channel, every fiscal year.** In the $3,000 table,
  PO orders in the five $100 bins just below $3,000 outnumber those just above by a large factor, and
  the single bin ending at $3,000 is the tallest. This is where the rules say the single-quote band
  ends, so the location matches the rule. The pile is weaker in the later years for PO in absolute
  numbers because there are fewer PO orders then (see orders per year), but the ratio stays high.
- **Delivery orders (DO/DOM) show only a mild pile at $3,000 and none that stands out at $5,000.**
  That is consistent with delivery orders being releases against a master agreement priced earlier,
  where the bands are not applied per release (not confirmed from the rules).
- **Large thresholds are noisy.** At $50,000, $78,000 and $100,000 there are only tens of orders in
  each window per year, and the below/above ratios swing both ways (for $78,000 some years have more
  orders above than below). I see no clear pile at $78,000 and no clear move when the state threshold
  rose on 1 Sep 2025 (FY2025/FY2026 vs earlier). With so few orders per cell this is not evidence of
  either presence or absence of bunching; Phase 1 needs pooled estimates.
- **No visible shift of a pile when a threshold moved.** The only confirmed move (state, Sep 2025)
  has one fiscal year after it (FY2026) plus October 2026. A pile at the old $50,000 does not
  disappear and none appears at $100,000 in the tables. The City's own $78,000/$100,000 change is not
  dated, so a before/after test cannot yet be set up.
- **Share of small orders changes over time** (see order-size distribution): the shift between FY2021
  and later years and the FY2026 drop in the median are driven by the mix of channels, not by a rule
  change I can identify. Treat it as a composition effect until checked.

## 5. Problems found

1. The City's $78,000 and its move to $100,000 are not confirmed; the only dated change is the state's.
2. All sources are secondary; section-level citations are missing (the tool gave redirects only).
3. No P-card channel in the data; small purchases are incomplete by construction.
4. 10 lines flagged exact-repeat rows were kept (they sit in the totals); `flag_amount_only` (a
   large share of lines) and `flag_nonstandard_po_format` lines were also kept since they are order
   values; none is non-positive. Exclusions, if any, belong to a later cleaning step.
5. Dates run into Oct 2026, so FY2027 is a one-month stub.
6. Unit caveat: a single order may bundle lines that were bought at different times; thresholds may be
   assessed on a requisition or contract rather than the order total. The counts use the order.

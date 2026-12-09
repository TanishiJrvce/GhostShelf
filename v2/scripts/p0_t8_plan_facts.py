"""Phase 0, Task 8: re-measure the numbers the plan relies on, on the verified lines.

Every number below states its method in `method`. Plan values come from the project brief and are compared with
the recomputed ones in results/p0/plan_facts.csv.

Definitions (chosen from how each institution records an order, not from convenience):
  Iowa order occasion  = store x date (before Sep 2025 an invoice id is only a line; after, an order).
  ORII order occasion  = invoice.
  usage (b, p, year)   = total units of product p bought by buyer b in that year (calendar year; for ORII,
                         January-November so the two windows are the same length: the data end 9 Dec 2011).
  order size           = units of product p on one order occasion.
  Same-period slope    = log(avg order size in Y) on log(usage in Y) with product fixed effects. This slope is
                         partly mechanical (avg size = usage / orders), the accounting trap in the brief.
  Previous-year slope  = log(avg order size in Y) on log(usage in Y-1), product fixed effects.
  Instrumented slope   = same, instrumenting log usage in Y-1 with log usage in Y-2 (2SLS with fixed effects).
  Gap slope            = within buyer-product pair, log order size on log(days to the pair's next order).
                         The last order of each pair is dropped (its gap is cut off by the end of the data).
  Posted-price change (ORII)  : product-month price = most common price on registered-list lines; change =
                         differs from the previous month's price for the same product by more than 0.5 pence.
  Price rise (Iowa)    : item-month price = most common cent-rounded paid price per bottle; rise = more than
                         max(1.1 cents, 0.2%) above the item's previous observed month (consecutive months only).
                         Nov-Dec 2025 excluded (money rounded to whole numbers).

Usage: python scripts/p0_t8_plan_facts.py        (about a minute)
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LINES = ROOT / "data" / "lines"
OUT = ROOT / "results" / "p0"
ROWS = []
t0 = time.time()


def add(market, fact, plan, value, method, unit=""):
    ROWS.append(dict(market=market, fact=fact, plan_value=plan, recomputed=value, unit=unit, method=method))
    print(f"{market:17s} {fact:55s} plan={plan!s:12s} new={value}", flush=True)


def demean(df, cols, by):
    g = df.groupby(by)[cols]
    return df[cols] - g.transform("mean")


def fe_slope(df, y, x, by, z=None):
    d = demean(df, [y, x] + ([z] if z else []), by)
    if z:
        return float((d[z] * d[y]).sum() / (d[z] * d[x]).sum())
    return float((d[x] * d[y]).sum() / (d[x] ** 2).sum())


# ===================================================================================== IOWA
files = sorted((LINES / "iowa").glob("lines_*.parquet"))
io = pd.concat([pd.read_parquet(f, columns=["date", "buyer", "product", "quantity", "sales_dollars", "flag_rounded_money"])
                for f in files], ignore_index=True)
io["buyer"] = io["buyer"].astype("int32")
io["product"] = io["product"].astype("int32")
io["year"] = io["date"].dt.year.astype("int16")

# order occasions
sd = io.groupby(["buyer", "date"], sort=False)["product"].nunique().rename("n_products").reset_index()
add("iowa", "products per order day (median)", 24, float(sd["n_products"].median()), "distinct items per store-day, verified lines")
add("iowa", "products per order day (mean)", "", round(float(sd["n_products"].mean()), 2), "same")
sdd = sd[["buyer", "date"]].sort_values(["buyer", "date"])
gap = sdd.groupby("buyer")["date"].diff().dt.days.dropna()
add("iowa", "share of gaps exactly 7 days", 0.53, round(float((gap == 7).mean()), 4), "gaps between a store's consecutive order days, all years", "share")
add("iowa", "share of gaps a multiple of 7", 0.68, round(float((gap % 7 == 0).mean()), 4), "same", "share")

# item-level order lines: units per (buyer, product, date)
ol = io.groupby(["buyer", "product", "date"], sort=False)["quantity"].sum().rename("q").reset_index()
ol["year"] = ol["date"].dt.year.astype("int16")


def usage_table(ol, year):
    g = ol[ol["year"] == year].groupby(["buyer", "product"], sort=False).agg(usage=("q", "sum"), n=("q", "size"))
    g.columns = [f"usage_{year}", f"n_{year}"]
    return g


Y = 2024
u = usage_table(ol, Y).join(usage_table(ol, Y - 1), how="inner").join(usage_table(ol, Y - 2), how="left").reset_index()
u["avg_size"] = u[f"usage_{Y}"] / u[f"n_{Y}"]
u["ly"] = np.log(u["avg_size"])
u["lx_same"] = np.log(u[f"usage_{Y}"])
u["lx_prev"] = np.log(u[f"usage_{Y-1}"])
u["lz"] = np.log(u[f"usage_{Y-2}"])
# negative usage possible? verified lines have positive quantity only, so no
a = u.copy()
add("iowa", f"order-size slope on same-year usage ({Y})", 0.54, round(fe_slope(a, "ly", "lx_same", "product"), 3),
    f"pairs with orders in {Y} and {Y-1}; product FE; n={len(a)}", "slope")
add("iowa", f"order-size slope on previous-year usage ({Y-1})", 0.38, round(fe_slope(a, "ly", "lx_prev", "product"), 3),
    f"same pairs; n={len(a)}", "slope")
b = u.dropna(subset=["lz"])
add("iowa", f"slope on {Y-1} usage instrumented by {Y-2}", 0.48, round(fe_slope(b, "ly", "lx_prev", "product", z="lz"), 3),
    f"pairs active in {Y-2},{Y-1},{Y}; 2SLS with product FE; n={len(b)}", "slope")
add("iowa", f"previous-year slope on the instrument sample ({Y-2}-{Y})", "", round(fe_slope(b, "ly", "lx_prev", "product"), 3),
    f"OLS on the same n={len(b)} pairs, to separate the sample change from the instrument", "slope")

# gap slope within pair
ol = ol.sort_values(["buyer", "product", "date"])
ol["gap_days"] = ol.groupby(["buyer", "product"], sort=False)["date"].diff(-1).dt.days.mul(-1)
gg = ol.dropna(subset=["gap_days"])
gg = gg[gg["gap_days"] > 0].copy()
gg["lq"] = np.log(gg["q"])
gg["lg"] = np.log(gg["gap_days"])
pair = gg["buyer"].astype("int64") * 100000 + gg["product"].astype("int64")
gg["pair"] = pair
cnt = gg.groupby("pair")["lq"].transform("size")
gg = gg[cnt >= 2]
add("iowa", "slope of order size on gap to next order", 0.38, round(fe_slope(gg, "lq", "lg", "pair"), 3),
    f"within buyer-item pair, days to next order of that item; n={len(gg)} order-gaps", "slope")

# price rises by calendar month
p = io[~io["flag_rounded_money"]][["date", "product", "quantity", "sales_dollars"]].copy()
p["ppb"] = (p["sales_dollars"] / p["quantity"]).round(2)
p["ym"] = p["date"].dt.year * 12 + p["date"].dt.month - 1
c = p.groupby(["product", "ym", "ppb"], sort=False).size().rename("n").reset_index()
c = c.sort_values(["product", "ym", "n", "ppb"], ascending=[True, True, False, True]).drop_duplicates(["product", "ym"])
c = c.sort_values(["product", "ym"])
c["prev_ppb"] = c.groupby("product")["ppb"].shift()
c["prev_ym"] = c.groupby("product")["ym"].shift()
c = c[c["prev_ym"] == c["ym"] - 1]
c["rise"] = c["ppb"] > c["prev_ppb"] + np.maximum(0.011, 0.002 * c["prev_ppb"])
c["fall"] = c["ppb"] < c["prev_ppb"] - np.maximum(0.011, 0.002 * c["prev_ppb"])
c["cal_month"] = (c["ym"] % 12) + 1
c["year"] = c["ym"] // 12
bym = c.groupby("cal_month").agg(item_months=("rise", "size"), rise_share=("rise", "mean"), fall_share=("fall", "mean"))
bym.to_csv(OUT / "plan_facts_iowa_rise_by_calendar_month.csv")
byym = c.groupby(["year", "cal_month"]).agg(item_months=("rise", "size"), rise_share=("rise", "mean")).reset_index()
byym.to_csv(OUT / "plan_facts_iowa_rise_by_year_month.csv", index=False)
nd = bym.loc[[11, 12], "rise_share"]
ear = bym.loc[1:10, "rise_share"]
add("iowa", "share of item-months with a price rise, Nov-Dec", "0.7-1.0%", f"{100*nd.min():.2f}-{100*nd.max():.2f}%",
    "item-month modal price vs previous month, consecutive months, Nov-Dec 2025 excluded", "share")
add("iowa", "share of item-months with a price rise, Jan-Oct", "1.3-2.2%", f"{100*ear.min():.2f}-{100*ear.max():.2f}%", "same", "share")
del io, ol, gg, p, c

# ===================================================================================== ORII
o = pd.read_parquet(LINES / "online_retail_ii" / "lines.parquet",
                    columns=["order_id", "date", "buyer", "product", "quantity", "price_paid", "channel"])
inv = o.groupby("order_id")["product"].nunique()
add("online_retail_ii", "products per invoice (median)", 15, float(inv.median()), "distinct product codes per invoice, verified lines")
add("online_retail_ii", "products per invoice (mean)", "", round(float(inv.mean()), 2), "same")
r = o[o["channel"] == "registered_list"].copy()
r["ym"] = r["date"].dt.year * 12 + r["date"].dt.month - 1
c = r.groupby(["product", "ym", "price_paid"], sort=False).size().rename("n").reset_index()
c = c.sort_values(["product", "ym", "n", "price_paid"], ascending=[True, True, False, True]).drop_duplicates(["product", "ym"])
c = c.sort_values(["product", "ym"])
c["prev"] = c.groupby("product")["price_paid"].shift()
c["prev_ym"] = c.groupby("product")["ym"].shift()
cc = c[c["prev_ym"] == c["ym"] - 1]
add("online_retail_ii", "share of product-months with a posted price change", 0.023,
    round(float(((cc["price_paid"] - cc["prev"]).abs() > 0.005).mean()), 4),
    f"registered-list modal price vs previous month, consecutive months; n={len(cc)}", "share")
# the same on all months (a product missing a month does not break the chain)
c["chg"] = (c["price_paid"] - c["prev"]).abs() > 0.005
add("online_retail_ii", "same, allowing gaps between observed months", "", round(float(c.loc[c["prev"].notna(), "chg"].mean()), 4),
    f"n={int(c['prev'].notna().sum())}", "share")

# slopes on ORII: Jan-Nov of 2010 (previous) and 2011 (orders)
o2 = o[o["buyer"].notna() & (o["date"].dt.month <= 11)].copy()
o2["year"] = o2["date"].dt.year.astype("int16")
ol = o2.groupby(["buyer", "product", "order_id", "year"], sort=False)["quantity"].sum().rename("q").reset_index()


def ut(year):
    g = ol[ol["year"] == year].groupby(["buyer", "product"]).agg(u=("q", "sum"), n=("q", "size"))
    g.columns = [f"usage_{year}", f"n_{year}"]
    return g


u = ut(2011).join(ut(2010), how="inner").reset_index()
u["ly"] = np.log(u["usage_2011"] / u["n_2011"])
u["lx_same"] = np.log(u["usage_2011"])
u["lx_prev"] = np.log(u["usage_2010"])
u = u[np.isfinite(u[["ly", "lx_same", "lx_prev"]]).all(axis=1)]
add("online_retail_ii", "order-size slope on same-period usage (Jan-Nov 2011)", 0.81, round(fe_slope(u, "ly", "lx_same", "product"), 3),
    f"registered buyers; pairs ordering in Jan-Nov 2010 and 2011; product FE; n={len(u)}", "slope")
add("online_retail_ii", "order-size slope on previous-year usage (Jan-Nov 2010)", 0.55, round(fe_slope(u, "ly", "lx_prev", "product"), 3),
    f"same pairs; n={len(u)}", "slope")
# gap slope
o3 = o[o["buyer"].notna()].groupby(["buyer", "product", "order_id"], sort=False).agg(q=("quantity", "sum"), date=("date", "first")).reset_index()
o3 = o3.sort_values(["buyer", "product", "date", "order_id"])
o3["gap_days"] = o3.groupby(["buyer", "product"], sort=False)["date"].diff(-1).dt.days.mul(-1)
g3 = o3[o3["gap_days"] > 0].copy()          # same-day second invoices have gap 0: no information on timing
g3["lq"] = np.log(g3["q"])
g3["lg"] = np.log(g3["gap_days"])
g3["pair"] = g3["buyer"].astype(str) + "|" + g3["product"]
g3 = g3[g3.groupby("pair")["lq"].transform("size") >= 2]
add("online_retail_ii", "slope of order size on gap to next order", 0.13, round(fe_slope(g3, "lq", "lg", "pair"), 3),
    f"within buyer-product pair, days to next invoice with that product (same-day gaps dropped); n={len(g3)}", "slope")

# ===================================================================================== AUSTIN
a = pd.read_parquet(LINES / "austin" / "lines.parquet", columns=["order_id", "buyer", "vendor"])
add("austin", "lines", 68546, int(len(a)), "verified lines (no row removed)")
add("austin", "orders", 37655, int(a["order_id"].nunique()), "distinct purchase_order")
add("austin", "departments", 45, int(a["buyer"].nunique()), "distinct 4-digit department code in the PO number")
add("austin", "vendors", 2133, int(a["vendor"].nunique()), "distinct vendor_code")

df = pd.DataFrame(ROWS)


def changed(r):
    try:
        pv = float(str(r["plan_value"]).replace("%", ""))
        nv = float(str(r["recomputed"]).replace("%", ""))
    except ValueError:
        return "see ranges" if r["plan_value"] != "" else ""
    if r["plan_value"] == "":
        return ""
    tol = 0.05 * abs(pv) if r["unit"] != "slope" else 0.05
    return "NO" if abs(pv - nv) <= max(tol, 0.5 if r["unit"] == "" and pv > 5 else tol) else "YES"


df["changed"] = df.apply(changed, axis=1)
df.to_csv(OUT / "plan_facts.csv", index=False)
print(f"done in {time.time()-t0:.0f}s")

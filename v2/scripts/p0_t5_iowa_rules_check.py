"""Phase 0, Task 5: check Iowa's institutional rules against the verified lines.

What the institution implies (so what we test):
  * ABD (state) is the only wholesaler and charges every licensee the same price whatever the quantity
    -> within an item and day, the paid price per bottle must be one number (up to cent rounding of the invoice).
  * A split-case charge may make partial cases dearer -> compare partial-case lines with full-case lines.
  * Price changes are filed 20 business days ahead and take effect on dates the division chooses
    -> days of the month, weekdays and spells (temporary cuts = down then back up).
  * Delivery runs on a route calendar -> each store should order on a fixed weekday, weekly.
  * Weekend order dates are not part of that calendar -> who/when are they?

Cent rounding: sales_dollars is recorded to the cent, so a bottle price implied by a line is only known to
+-0.005/bottles. Two lines are "consistent with one price" if their implied intervals overlap.
Rows with rounded money (Nov-Dec 2025) are excluded from the price checks, not from the order-cycle checks.

Usage: python scripts/p0_t5_iowa_rules_check.py [--sample YEAR]
Outputs: results/p0/iowa_rules_*.csv and iowa_rules_findings.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "p0"
F = {}
t0 = time.time()
sample = None
if "--sample" in sys.argv:
    sample = int(sys.argv[sys.argv.index("--sample") + 1])

cols = ["date", "buyer", "product", "quantity", "sales_dollars", "pack_size", "posted_price", "state_bottle_cost",
        "flag_weekend_date", "flag_rounded_money"]
files = sorted((ROOT / "data" / "lines" / "iowa").glob("lines_*.parquet"))
if sample:
    files = [f for f in files if str(sample) in f.name]
d = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
d["buyer"] = d["buyer"].astype("int32")
d["product"] = d["product"].astype("int32")
F["rows"] = int(len(d))
F["load_seconds"] = round(time.time() - t0, 1)

# ---------------------------------------------------------------- A. one price per item-day?
p = d[~d["flag_rounded_money"]].copy()
b = p["quantity"].values
p["lo"] = (p["sales_dollars"].values - 0.005) / b
p["hi"] = (p["sales_dollars"].values + 0.005) / b
p["ppb"] = p["sales_dollars"] / p["quantity"]
p["full_case"] = (p["quantity"] % p["pack_size"]) == 0
g = p.groupby(["product", "date"], sort=False)
agg = g.agg(lo=("lo", "max"), hi=("hi", "min"), n=("lo", "size"), ppb_min=("ppb", "min"), ppb_max=("ppb", "max"))
agg["consistent"] = agg["lo"] <= agg["hi"] + 1e-9
agg["year"] = agg.index.get_level_values("date").year
multi = agg[agg["n"] > 1]
F["item_days"] = int(len(agg))
F["item_days_with_2plus_lines"] = int(len(multi))
F["item_days_consistent_with_one_price_share"] = float(multi["consistent"].mean())
by_year = multi.groupby("year")["consistent"].agg(["size", "mean"]).rename(columns={"size": "item_days", "mean": "one_price_share"})
by_year.to_csv(OUT / "iowa_rules_one_price_by_year.csv")
# inconsistent item-days: do full-case and partial-case lines differ (split-case charge)?
bad_idx = multi.index[~multi["consistent"].values]
pb = p.set_index(["product", "date"]).loc[bad_idx].reset_index() if len(bad_idx) else p.iloc[0:0]
F["inconsistent_item_days"] = int(len(bad_idx))
if len(pb):
    gg = pb.groupby(["product", "date", "full_case"])["ppb"].median().unstack()
    both = gg.dropna()
    F["inconsistent_item_days_with_full_and_partial"] = int(len(both))
    if len(both):
        r = both[False] / both[True]
        F["partial_over_full_price_ratio_median"] = float(r.median())
        F["partial_over_full_price_ratio_quantiles"] = {str(q): float(r.quantile(q)) for q in (0.05, 0.25, 0.75, 0.95)}
        F["partial_dearer_share"] = float((r > 1.0005).mean())
# the same, restricted to full-case lines only: is a bigger order cheaper per bottle?
pf = p[p["full_case"]]
gf = pf.groupby(["product", "date"], sort=False).agg(lo=("lo", "max"), hi=("hi", "min"), n=("lo", "size"))
gf = gf[gf["n"] > 1]
F["full_case_only_item_days_consistent_share"] = float((gf["lo"] <= gf["hi"] + 1e-9).mean())

# ---------------------------------------------------------------- B. price-change dates
daily = agg.reset_index()[["product", "date", "lo", "hi"]]
daily["price"] = np.where(daily["lo"] <= daily["hi"], (daily["lo"] + daily["hi"]) / 2, np.nan)
daily = daily.dropna(subset=["price"]).sort_values(["product", "date"])
daily["prev_price"] = daily.groupby("product")["price"].shift()
daily["prev_date"] = daily.groupby("product")["date"].shift()
tol = np.maximum(0.011, 0.002 * daily["prev_price"])    # a change is more than cent rounding / 0.2%
chg = daily[(daily["price"] - daily["prev_price"]).abs() > tol].copy()
chg["rise"] = chg["price"] > chg["prev_price"]
chg["dom"] = chg["date"].dt.day
chg["dow"] = chg["date"].dt.day_name()
chg["gap_days_since_prev_obs"] = (chg["date"] - chg["prev_date"]).dt.days
F["price_changes"] = int(len(chg))
chg.groupby("dom").size().to_csv(OUT / "iowa_rules_change_day_of_month.csv")
chg.groupby("dow").size().to_csv(OUT / "iowa_rules_change_weekday.csv")
chg.groupby([chg["date"].dt.strftime("%Y-%m"), "rise"]).size().unstack(fill_value=0).to_csv(OUT / "iowa_rules_changes_by_month.csv")
F["change_day_of_month_top5"] = chg["dom"].value_counts().head(5).to_dict()
F["change_weekday_counts"] = chg["dow"].value_counts().to_dict()
F["share_changes_on_first_obs_day_of_month_1_to_3"] = float((chg["dom"] <= 3).mean())
F["share_rises"] = float(chg["rise"].mean())

# ---------------------------------------------------------------- C. temporary cuts: down, then back to the old price
ep = []
for prod, g2 in daily.groupby("product", sort=False):
    pr = g2["price"].values
    dt = g2["date"].values
    if len(pr) < 3:
        continue
    chg_i = np.flatnonzero(np.abs(np.diff(pr)) > np.maximum(0.011, 0.002 * pr[:-1])) + 1
    for k in range(len(chg_i) - 1):
        i, j = chg_i[k], chg_i[k + 1]
        before, during, after = pr[i - 1], pr[i], pr[j]
        if during < before * 0.998 and abs(after - before) <= max(0.011, 0.002 * before):
            ep.append((prod, dt[i], dt[j], before, during, (before - during) / before))
ep = pd.DataFrame(ep, columns=["product", "start", "end", "price_before", "price_cut", "cut_share"])
if len(ep):
    ep["days"] = (ep["end"] - ep["start"]).dt.days
    ep.to_csv(OUT / "iowa_rules_cut_episodes.csv", index=False)
    F["cut_episodes_down_then_back"] = int(len(ep))
    F["cut_days_quantiles"] = {str(q): float(ep["days"].quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    F["cut_depth_quantiles"] = {str(q): float(ep["cut_share"].quantile(q)) for q in (0.1, 0.5, 0.9)}
    F["cut_start_day_of_month_top5"] = pd.to_datetime(ep["start"]).dt.day.value_counts().head(5).to_dict()
    F["cut_episodes_by_year"] = pd.to_datetime(ep["start"]).dt.year.value_counts().sort_index().to_dict()

# ---------------------------------------------------------------- D. weekly cycle, after removing export copies
sd = d.groupby(["buyer", "date"], sort=False).size().rename("lines").reset_index().sort_values(["buyer", "date"])
sd["gap"] = sd.groupby("buyer")["date"].diff().dt.days
gp = sd["gap"].dropna()
F["store_days"] = int(len(sd))
F["gap_share_exactly_7"] = float((gp == 7).mean())
F["gap_share_multiple_of_7"] = float((gp % 7 == 0).mean())
F["gap_share_1_to_2_days"] = float(gp.isin([1, 2]).mean())
sd["dow"] = sd["date"].dt.dayofweek
# each store-year: share of its order days on its modal weekday
sd["year"] = sd["date"].dt.year
m = sd.groupby(["buyer", "year", "dow"]).size().rename("n").reset_index()
tot = m.groupby(["buyer", "year"])["n"].transform("sum")
mm = m[m["n"] == m.groupby(["buyer", "year"])["n"].transform("max")].drop_duplicates(["buyer", "year"])
mm = mm.assign(share=mm["n"] / tot.loc[mm.index])
F["store_year_modal_weekday_share_median"] = float(mm["share"].median())
F["store_year_modal_weekday_share_ge_0.8"] = float((mm["share"] >= 0.8).mean())
# stores per year with a single order weekday each week (>=80% on modal weekday) and >= 20 order days
big = mm.merge(sd.groupby(["buyer", "year"]).size().rename("days").reset_index(), on=["buyer", "year"])
F["store_years_with_20plus_order_days"] = int((big["days"] >= 20).sum())
F["median_order_days_per_store_year"] = float(big["days"].median())

# weekend dates: size, who, and what surrounds them
daily_rows = d.groupby("date").agg(rows=("quantity", "size"), stores=("buyer", "nunique"))
daily_rows["dow"] = daily_rows.index.day_name()
daily_rows.to_csv(OUT / "iowa_rules_daily_rows.csv")
wk = daily_rows[daily_rows.index.dayofweek >= 5]
wd = daily_rows[daily_rows.index.dayofweek < 5]
F["weekend_dates"] = int(len(wk))
F["weekend_median_rows_per_date"] = float(wk["rows"].median())
F["weekday_median_rows_per_date"] = float(wd["rows"].median())
top = wk.sort_values("rows", ascending=False).head(12)
ctx = []
for dt_, r in top.iterrows():
    for off in (-3, -2, -1, 0, 1, 2, 3):
        x = dt_ + pd.Timedelta(days=off)
        ctx.append(dict(weekend_date=dt_.date(), offset=off, date=x.date(), dow=x.day_name(),
                        rows=int(daily_rows["rows"].get(x, 0)), stores=int(daily_rows["stores"].get(x, 0))))
pd.DataFrame(ctx).to_csv(OUT / "iowa_rules_weekend_context.csv", index=False)
# do weekend store-days replace the store's usual weekday? (does the store also order within +-2 weekdays?)
w = sd[sd["dow"] >= 5][["buyer", "date"]]
near = sd[["buyer", "date"]].assign(d2=lambda x: x["date"])
mg = w.merge(near[["buyer", "date"]].rename(columns={"date": "other"}), on="buyer")
mg["delta"] = (mg["other"] - mg["date"]).dt.days
mg = mg[(mg["delta"].abs() <= 3) & (mg["delta"] != 0) & (mg["other"].dt.dayofweek < 5)]
F["weekend_store_days"] = int(len(w))
F["weekend_store_days_with_weekday_order_within_3_days_share"] = float(mg.drop_duplicates(["buyer", "date"]).shape[0] / max(len(w), 1))
sdw = sd[sd["dow"] >= 5]
F["weekend_store_day_lines_median"] = float(sdw["lines"].median())
F["weekday_store_day_lines_median"] = float(sd[sd["dow"] < 5]["lines"].median())

F["seconds_total"] = round(time.time() - t0, 1)
tag = f"_{sample}" if sample else ""
json.dump(F, open(OUT / f"iowa_rules_findings{tag}.json", "w"), indent=1, default=str)
print(json.dumps(F, indent=1, default=str))

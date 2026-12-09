"""Phase 0, Task 2 (Iowa), pass C: follow-ups on surprises from pass B.
 E1 weekend order dates: when, where, are they dates shifted?
 E2 the 22 RINV-without-negative and 22 negative-without-RINV rows
 E3 the 7 same-part repeats
 E4 rounding of money/volume fields by month (whole-number share) and effect on paid price
 E5 posted-price fields: first month non-empty
 E6 why 0.4% of item-months have >1 paid price in 2021-2024
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "p0"
F = {}
c = pd.read_parquet(ROOT / "data" / "interim" / "iowa_compact.parquet")
for k in ["part", "invoice_id", "month"]:
    c[k] = c[k].astype(str)
# dedupe cross-part repeats only (known artifact, D1): keep first occurrence of each hash
c = c.sort_values(["year", "part_no", "raw_row"]).reset_index(drop=True)
first = ~c.duplicated("hash", keep="first")
d = c[first].copy()
F["rows_after_removing_hash_repeats"] = int(len(d))

# E1 weekdays
d["dow"] = pd.to_datetime(d["date"]).dt.dayofweek  # 0=Mon
d["wk"] = np.where(d["dow"] >= 5, pd.to_datetime(d["date"]).dt.day_name(), "weekday")
w = d.groupby(["month", "wk"]).size().unstack(fill_value=0)
w["weekend_share"] = (w.get("Saturday", 0) + w.get("Sunday", 0)) / w.sum(axis=1)
w.to_csv(OUT / "iowa_weekend_by_month.csv")
wd_rows = d[d["dow"] >= 5]
top = wd_rows.groupby("date").size().sort_values(ascending=False).head(15)
F["top_weekend_dates"] = {str(k)[:10]: int(v) for k, v in top.items()}
F["weekend_rows_after_dedupe"] = int(len(wd_rows))
F["weekend_rows_stores"] = int(wd_rows["store_no"].nunique())
F["weekend_dates_n"] = int(wd_rows["date"].nunique())
# are weekend dates holidays? list dates with >2000 rows on weekends
big = wd_rows.groupby("date").size()
F["weekend_dates_over_2000_rows"] = {str(k)[:10]: int(v) for k, v in big[big > 2000].items()}

# E2
r = d[(d["invoice_id"].str.startswith("RINV")) ^ (d["sales_bottles"] < 0)]
r[["part", "raw_row", "invoice_id", "date", "store_no", "item_no", "sales_bottles", "sales_dollars"]].to_csv(
    OUT / "iowa_return_mismatch_rows.csv", index=False)

# E3
dd = d[d.duplicated("hash", keep=False)]
F["same_part_repeat_rows_after_dedupe"] = int(len(dd))
dd[["part", "raw_row", "invoice_id", "date", "store_no", "item_no", "sales_bottles", "sales_dollars"]].sort_values(
    ["invoice_id", "item_no"]).to_csv(OUT / "iowa_same_part_repeat_rows.csv", index=False)

# E4 rounding
mv = ["state_bottle_cost", "state_bottle_retail", "sales_bottles", "sales_dollars", "sales_liters", "sales_gallons"]
rows = []
for m, g in d.groupby("month"):
    rec = {"month": m, "rows": len(g)}
    for col in mv:
        v = g[col].dropna()
        rec[col + "_whole"] = float((v == v.round()).mean()) if len(v) else np.nan
        rec[col + "_nonnull"] = float(g[col].notna().mean())
    rec["dollars_2dp_share"] = float(((g["sales_dollars"] * 100).round(6) % 1 == 0).mean())
    rec["gallons_distinct_dp_gt2"] = float(((g["sales_gallons"] * 100).round(6) % 1 != 0).mean())
    rows.append(rec)
pd.DataFrame(rows).to_csv(OUT / "iowa_rounding_by_month.csv", index=False)

# E5
nn = d[d["state_bottle_cost"].notna()]
F["first_date_cost_nonempty"] = str(nn["date"].min())[:10]
F["first_date_retail_nonempty"] = str(d[d["state_bottle_retail"].notna()]["date"].min())[:10]
F["share_rows_cost_nonempty_after_first"] = float(d.loc[d["date"] >= nn["date"].min(), "state_bottle_cost"].notna().mean())

# E6
v = d[(d["sales_bottles"] > 0) & (d["sales_dollars"] > 0) & ~d["invoice_id"].str.startswith("RINV")].copy()
v["ppb"] = (v["sales_dollars"] / v["sales_bottles"]).round(4)
g = v.groupby(["item_no", "month"])["ppb"].nunique().rename("n").reset_index()
multi = g[(g["n"] > 1) & (g["month"] < "2025-07")]
m = v.merge(multi[["item_no", "month"]], on=["item_no", "month"])
# within these item-months: is the price change at a date inside the month?
mm = m.groupby(["item_no", "month", "ppb"])["date"].agg(["min", "max", "size"]).reset_index()
mm["first_day"] = pd.to_datetime(mm["min"]).dt.day
F["multi_price_item_months_pre2025_07"] = int(len(multi))
F["multi_price_item_months_pre2025_07_share"] = float(len(multi) / (g["month"] < "2025-07").sum())
# do the prices in such an item-month occupy disjoint date ranges (a mid-month change) or interleave (quantity-dependent)?
def disjoint(df):
    df = df.sort_values("min")
    return bool((pd.to_datetime(df["min"]).iloc[1:].values > pd.to_datetime(df["max"]).iloc[:-1].values).all())
dj = mm.groupby(["item_no", "month"]).apply(disjoint)
F["multi_price_item_months_disjoint_dates_share"] = float(dj.mean())
mm.groupby(["item_no", "month"]).apply(lambda x: x).head(0)
sample = mm.merge(dj.rename("disjoint").reset_index(), on=["item_no", "month"]).head(60)
sample.to_csv(OUT / "iowa_multi_price_sample.csv", index=False)
# day-of-month on which price changes occur among disjoint cases
chg = mm.merge(dj[dj].reset_index()[["item_no", "month"]], on=["item_no", "month"])
chg = chg.sort_values(["item_no", "month", "min"]).groupby(["item_no", "month"]).nth(1)
F["price_change_first_day_of_month_dist_top"] = chg["first_day"].value_counts().head(10).to_dict()

json.dump(F, open(OUT / "iowa_findings_c.json", "w"), indent=1, default=str)
print(json.dumps(F, indent=1, default=str))

"""Phase 0, Task 2 (Iowa), pass B: duplicates, returns, price semantics, delivery weekday, store stability.

Reads data/interim/iowa_compact.parquet (written by pass A).
Writes results/p0/iowa_*.csv and results/p0/iowa_findings.json (every number a script produced).

Questions answered (each is a lead from the project brief, re-measured here):
 D1  Which rows are exact repeats, and do they come from overlapping export parts?
 D2  Returns: RINV invoices vs negative bottles.
 D3  Is the paid price per bottle (sales_dollars / sales_bottles) one number per item-month?
     Does it equal state_bottle_retail once that field exists?
 D4  Do sales_dollars / sales_liters / sales_gallons follow from bottles x volume (and where do they stop doing so)?
 D5  Weekday of ordered_on.
 D6  Store numbers: stable across the 2025 system change?
 D7  When does the invoice id identify a whole order (store-day)?
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "p0"
F = {}

c = pd.read_parquet(ROOT / "data" / "interim" / "iowa_compact.parquet")
c["part"] = c["part"].astype(str)
c["invoice_id"] = c["invoice_id"].astype(str)
c["month"] = c["month"].astype(str)
F["raw_rows"] = int(len(c))

# ---------------- D1 repeats ----------------
c["_dup_first"] = ~c.duplicated("hash", keep="first")   # False for 2nd+ occurrence
c["_grp_size"] = c.groupby("hash")["hash"].transform("size")
first_part = c.groupby("hash")["part"].transform("first")
first_row = c.groupby("hash")["raw_row"].transform("first")
dups = c[~c["_dup_first"]].copy()
dups["first_part"] = first_part[dups.index]
dups["first_row"] = first_row[dups.index]
dups["same_part"] = dups["part"] == dups["first_part"]
F["exact_repeat_rows_total"] = int(len(dups))
F["exact_repeat_rows_cross_part"] = int((~dups["same_part"]).sum())
F["exact_repeat_rows_same_part"] = int(dups["same_part"].sum())
by_year = c.groupby("year").agg(rows=("hash", "size"), distinct=("hash", "nunique")).reset_index()
by_year["repeats"] = by_year["rows"] - by_year["distinct"]
by_year["repeat_share"] = by_year["repeats"] / by_year["rows"]
by_year.to_csv(OUT / "iowa_repeats_by_year.csv", index=False)
pair = (dups.groupby(["year", "first_part", "part", "same_part"]).size().rename("repeat_rows").reset_index())
pair.to_csv(OUT / "iowa_repeats_by_part_pair.csv", index=False)

# For cross-part repeats: is it a contiguous block (tail of earlier part = head of later part)?
x = dups[~dups["same_part"]]
blocks = []
for (part, fp), g in x.groupby(["part", "first_part"]):
    blocks.append(dict(later_part=part, earlier_part=fp, rows=len(g),
                       later_row_min=int(g["raw_row"].min()), later_row_max=int(g["raw_row"].max()),
                       earlier_row_min=int(g["first_row"].min()), earlier_row_max=int(g["first_row"].max()),
                       later_block_contiguous=bool(g["raw_row"].max() - g["raw_row"].min() + 1 == len(g)),
                       earlier_part_rows=int((c["part"] == fp).sum()),
                       date_min=str(g["date"].min())[:10], date_max=str(g["date"].max())[:10]))
pd.DataFrame(blocks).to_csv(OUT / "iowa_repeat_blocks.csv", index=False)

# same-part repeats: genuine duplicate lines? (same invoice, same item, same everything)
sp = dups[dups["same_part"]]
F["same_part_repeat_share_with_neg_bottles"] = float((sp["sales_bottles"] < 0).mean()) if len(sp) else None
sp.groupby(["year", "part"]).size().rename("rows").reset_index().to_csv(OUT / "iowa_repeats_same_part.csv", index=False)

# ---------------- D2 returns ----------------
c["is_rinv"] = c["invoice_id"].str.startswith("RINV")
c["neg_bottles"] = c["sales_bottles"] < 0
ct = pd.crosstab(c["is_rinv"], c["neg_bottles"])
ct.to_csv(OUT / "iowa_returns_crosstab.csv")
F["rinv_rows"] = int(c["is_rinv"].sum())
F["neg_bottles_rows"] = int(c["neg_bottles"].sum())
F["rinv_and_neg"] = int((c["is_rinv"] & c["neg_bottles"]).sum())
F["rinv_not_neg"] = int((c["is_rinv"] & ~c["neg_bottles"]).sum())
F["neg_not_rinv"] = int((~c["is_rinv"] & c["neg_bottles"]).sum())
F["zero_bottles_rows"] = int((c["sales_bottles"] == 0).sum())
ret = c[c["is_rinv"] | c["neg_bottles"]]
ret.groupby("year").size().rename("return_rows").reset_index().to_csv(OUT / "iowa_returns_by_year.csv", index=False)
# Do returns reference an original invoice? RINV number vs INV number overlap
rn = c.loc[c["is_rinv"], "invoice_id"].str.replace("RINV-", "", regex=False)
inv_ids = set(c.loc[~c["is_rinv"], "invoice_id"].str.replace("INV-", "", regex=False).unique())
F["rinv_distinct_ids"] = int(rn.nunique())
F["rinv_ids_that_equal_an_INV_id"] = int(rn.drop_duplicates().isin(inv_ids).sum())

# ---------------- D3 paid vs posted ----------------
v = c[(c["sales_bottles"] > 0) & (c["sales_dollars"] > 0) & ~c["is_rinv"]].copy()
v["paid_ppb"] = (v["sales_dollars"] / v["sales_bottles"]).round(4)
g = v.groupby(["item_no", "month"])["paid_ppb"].agg(["nunique", "size"]).reset_index()
F["item_months"] = int(len(g))
F["item_months_one_price"] = int((g["nunique"] == 1).sum())
F["item_months_one_price_share"] = float((g["nunique"] == 1).mean())
F["lines_in_one_price_item_months_share"] = float(g.loc[g["nunique"] == 1, "size"].sum() / g["size"].sum())
g["year"] = g["month"].str[:4]
g.groupby("year").apply(lambda d: pd.Series(dict(item_months=len(d), one_price_share=(d["nunique"] == 1).mean(),
                                                  lines=d["size"].sum()))).reset_index().to_csv(
    OUT / "iowa_one_price_by_year.csv", index=False)
# when does the price vary within item-month? compare spread
multi = g[g["nunique"] > 1]
F["item_months_multi_price"] = int(len(multi))
# paid vs posted retail where posted exists
p = v[v["state_bottle_retail"].notna()].copy()
F["lines_with_posted_retail"] = int(len(p))
F["first_month_with_posted_retail"] = str(p["month"].min()) if len(p) else None
if len(p):
    p["diff"] = (p["paid_ppb"] - p["state_bottle_retail"]).abs()
    F["paid_equals_posted_retail_share_tol0.01"] = float((p["diff"] < 0.011).mean())
    p["ratio_retail_cost"] = p["state_bottle_retail"] / p["state_bottle_cost"]
    F["retail_over_cost_median"] = float(p["ratio_retail_cost"].median())
    F["retail_over_cost_share_1.5"] = float((p["ratio_retail_cost"].round(2) == 1.5).mean())
    p.groupby("month").apply(lambda d: pd.Series(dict(lines=len(d), paid_eq_posted=(d["diff"] < 0.011).mean(),
                                                      retail_over_cost_median=d["ratio_retail_cost"].median()))
                             ).reset_index().to_csv(OUT / "iowa_paid_vs_posted_by_month.csv", index=False)

# Does the price depend on quantity? within item-month, correlation between bottles and paid_ppb (only multi-price ones)
if len(multi):
    m = v.merge(multi[["item_no", "month"]], on=["item_no", "month"])
    m["case"] = m["sales_bottles"] % m["pack"] == 0
    F["multi_price_lines"] = int(len(m))
    F["multi_price_lines_full_case_share"] = float(m["case"].mean())
    F["all_lines_full_case_share"] = float(((v["sales_bottles"] % v["pack"]) == 0).mean())

# ---------------- D4 internal consistency of money / volume ----------------
v["liters_calc"] = v["sales_bottles"] * v["bottle_volume_ml"] / 1000
v["liters_ok"] = (v["liters_calc"] - v["sales_liters"]).abs() < 0.011
v["gal_ok"] = (v["sales_liters"] * 0.264172 - v["sales_gallons"]).abs() < 0.011
v.groupby("month").agg(lines=("liters_ok", "size"), liters_ok=("liters_ok", "mean"), gal_ok=("gal_ok", "mean")
                       ).reset_index().to_csv(OUT / "iowa_volume_consistency_by_month.csv", index=False)

# ---------------- D5 weekday ----------------
c["weekday"] = pd.to_datetime(c["date"]).dt.day_name()
wd = pd.crosstab(c["year"], c["weekday"])
wd.to_csv(OUT / "iowa_weekday_by_year.csv")
F["weekend_rows"] = int(c["weekday"].isin(["Saturday", "Sunday"]).sum())

# ---------------- D6 stores ----------------
s = c.groupby("year")["store_no"].nunique()
F["stores_by_year"] = {int(k): int(v_) for k, v_ in s.items()}
y24 = set(c.loc[c["year"] == 2024, "store_no"].dropna())
y25 = set(c.loc[c["year"] == 2025, "store_no"].dropna())
F["stores_2024_also_in_2025_share"] = float(len(y24 & y25) / len(y24))
F["stores_2025_also_in_2024_share"] = float(len(y24 & y25) / len(y25))
c["is_new_fmt"] = c["month"] >= "2025-09"
n25 = c[c["month"] >= "2025-09"]
n25_pre = c[(c["month"] >= "2025-06") & (c["month"] < "2025-09")]
F["stores_sep_dec2025"] = int(n25["store_no"].nunique())
F["stores_jun_aug2025"] = int(n25_pre["store_no"].nunique())
F["stores_sep_dec2025_in_jun_aug_share"] = float(len(set(n25["store_no"]) & set(n25_pre["store_no"])) / n25["store_no"].nunique())

# ---------------- D7 what does an invoice id identify? ----------------
k = c[~c["is_rinv"]].groupby("invoice_id").agg(stores=("store_no", "nunique"), days=("date", "nunique"),
                                              lines=("hash", "size"), month=("month", "first")).reset_index()
k["period"] = np.where(k["month"] >= "2025-09", "2025-09+", "before 2025-09")
k.groupby("period").apply(lambda d: pd.Series(dict(
    invoices=len(d), mean_lines=d["lines"].mean(), median_lines=d["lines"].median(),
    one_store_one_day_share=((d["stores"] == 1) & (d["days"] == 1)).mean()))).reset_index().to_csv(
    OUT / "iowa_invoice_identity.csv", index=False)
# store-day grouping: how many invoices per store-day, lines per store-day
sd = c[~c["is_rinv"]].groupby(["store_no", "date"]).agg(inv=("invoice_id", "nunique"), lines=("hash", "size"),
                                                         month=("month", "first")).reset_index()
sd["period"] = np.where(sd["month"] >= "2025-09", "2025-09+", "before 2025-09")
sd.groupby("period").apply(lambda d: pd.Series(dict(store_days=len(d), invoices_per_storeday=d["inv"].mean(),
                                                    lines_per_storeday=d["lines"].mean()))).reset_index().to_csv(
    OUT / "iowa_storeday_structure.csv", index=False)

json.dump(F, open(OUT / "iowa_findings.json", "w"), indent=1, default=str)
print(json.dumps(F, indent=1, default=str))

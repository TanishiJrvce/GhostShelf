"""Phase 0, Iowa: profile every field of the raw parquet copy, year by year (python scripts/p0_iowa_profile.py).

Writes results/p0/iowa_profile.json. Read-only: nothing is cleaned here; the profile decides the cleaning rules.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "data" / "interim" / "iowa"
OUT = ROOT / "results" / "p0"
OUT.mkdir(parents=True, exist_ok=True)

prof = {}
for year in range(2021, 2026):
    d = pd.read_parquet(IN / f"raw_{year}.parquet")
    p = {"rows": len(d)}
    p["empty_share"] = {c: round(float((d[c].str.strip() == "").mean()), 6) for c in d.columns}
    num = {}
    for c in ["store_no", "pack", "bottle_volume_ml", "state_bottle_cost", "state_bottle_retail",
              "sales_bottles", "sales_dollars", "sales_liters", "sales_gallons", "category_code", "vendor_number"]:
        x = pd.to_numeric(d[c].str.strip(), errors="coerce")
        nonempty = d[c].str.strip() != ""
        num[c] = {"unparseable_nonempty": int((x.isna() & nonempty).sum()), "min": float(np.nanmin(x)) if x.notna().any() else None,
                  "max": float(np.nanmax(x)) if x.notna().any() else None, "zero": int((x == 0).sum()), "negative": int((x < 0).sum()),
                  "non_integer": int(((x % 1) != 0).sum())}
        d[c + "_n"] = x
    p["numeric"] = num
    dt = pd.to_datetime(d["ordered_on"], errors="coerce", format="%Y-%m-%d")
    p["dates"] = {"unparseable": int(dt.isna().sum()), "min": str(dt.min().date()), "max": str(dt.max().date()),
                  "outside_year": int((dt.dt.year != year).sum()),
                  "weekday_share": {k: round(float(v), 4) for k, v in dt.dt.day_name().value_counts(normalize=True).items()}}
    # invoice id structure
    inv = d["invoice_id"].str.strip()
    m = inv.str.extract(r"^INV-(\d+)$")[0]
    p["invoice"] = {"not_INV_digits": int(m.isna().sum()), "digit_lengths": m.str.len().value_counts().to_dict(),
                    "duplicate_invoice_ids": int(inv.duplicated().sum())}
    d["inv_num"] = m
    d["order_prefix"] = m.str[:-5]
    d["line_suffix"] = pd.to_numeric(m.str[-5:], errors="coerce")
    sd = d.groupby(["store_no", "ordered_on"])
    p["invoice"]["prefixes_per_store_day"] = sd["order_prefix"].nunique().value_counts().head(6).to_dict()
    p["invoice"]["store_days_per_prefix"] = d.groupby("order_prefix")[["store_no", "ordered_on"]].nunique().max().to_dict()
    p["invoice"]["max_line_suffix"] = float(d["line_suffix"].max())
    # exact duplicates
    p["exact_duplicate_rows"] = int(d.drop(columns=["source_file"]).duplicated().sum())
    # price per bottle and consistency
    ok = (d["sales_bottles_n"] > 0) & (d["sales_dollars_n"] > 0)
    ppb = (d["sales_dollars_n"] / d["sales_bottles_n"]).where(ok)
    d["ppb"] = ppb.round(2)
    d["month"] = d["ordered_on"].str[:7]
    g = d[ok].groupby(["item_no", "month"])["ppb"]
    nprice = g.nunique()
    modal_share = d[ok].groupby(["item_no", "month"])["ppb"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    p["price"] = {"item_months": int(len(nprice)), "share_item_months_one_price": round(float((nprice == 1).mean()), 4),
                  "line_weighted_share_at_modal_price": round(float(np.average(modal_share, weights=g.size())), 4),
                  "ppb_quantiles": {q: float(ppb.quantile(q)) for q in [0.01, 0.5, 0.99]}}
    liters_implied = d["sales_bottles_n"] * d["bottle_volume_ml_n"] / 1000
    p["liters_mismatch_share"] = round(float(((liters_implied - d["sales_liters_n"]).abs() > 0.011).mean()), 5)
    # quantity structure
    b = d["sales_bottles_n"]
    pk = d["pack_n"]
    p["quantity"] = {"bottles_quantiles": {q: float(b.quantile(q)) for q in [0.1, 0.5, 0.9, 0.99]},
                     "share_multiple_of_pack": round(float(((b % pk) == 0)[pk > 0].mean()), 4),
                     "share_below_pack": round(float((b < pk)[pk > 0].mean()), 4),
                     "pack_top": pk.value_counts().head(8).to_dict()}
    p["entities"] = {"stores": int(d["store_no"].nunique()), "items": int(d["item_no"].nunique()),
                     "item_no_non_digit": int((~d["item_no"].str.strip().str.fullmatch(r"\d+")).sum()),
                     "vendors": int(d["vendor_number"].nunique()), "categories": int(d["category_code"].nunique()),
                     "lines_per_store_day_median": float(sd.size().median())}
    prof[year] = p
    print(year, json.dumps({k: p[k] for k in ["rows", "dates", "invoice", "exact_duplicate_rows", "price", "quantity"]}, default=str)[:3000], flush=True)
(OUT / "iowa_profile.json").write_text(json.dumps(prof, indent=1, default=str))

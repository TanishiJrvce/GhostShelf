"""Phase 0, Task 2 (Iowa), pass A: field profile by month, invoice-ID formats, row hashes.

Reads data/interim/iowa/*.parquet (faithful, all-string copies of the raw CSV parts).
Writes
  results/p0/iowa_field_by_month.csv   per column x month: rows, empty, unparseable, zero, negative, whole-number share, min, max
  results/p0/iowa_field_profile.csv    per column over all rows
  results/p0/iowa_invoice_formats.csv  invoice-ID shape by month
  data/interim/iowa_compact.parquet    typed numeric columns + row hash, one row per raw row (for pass B)

Why: Iowa is an institutional record (state wholesaler system). Format changes over time are the main risk,
so every field is measured month by month, not just overall.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "interim" / "iowa"
OUT = ROOT / "results" / "p0"
OUT.mkdir(parents=True, exist_ok=True)

RAW_COLS = ["invoice_id", "ordered_on", "store_no", "store_name", "store_address", "store_city",
            "store_zip_code", "county_fips_code", "county_name", "category_code", "category_name",
            "vendor_number", "vendor_name", "item_no", "im_desc", "pack", "bottle_volume_ml",
            "state_bottle_cost", "state_bottle_retail", "sales_bottles", "sales_dollars",
            "sales_liters", "sales_gallons"]
NUMERIC = ["store_no", "store_zip_code", "county_fips_code", "category_code", "vendor_number", "item_no",
           "pack", "bottle_volume_ml", "state_bottle_cost", "state_bottle_retail", "sales_bottles",
           "sales_dollars", "sales_liters", "sales_gallons"]
MONEY_VOL = ["state_bottle_cost", "state_bottle_retail", "sales_bottles", "sales_dollars",
             "sales_liters", "sales_gallons"]


def invoice_shape(s: pd.Series) -> pd.Series:
    """INV-<11 digits> (old, one id per line-group of a store-day), INV-<=7 digits (new), RINV-..., other."""
    out = pd.Series("other", index=s.index)
    out[s.str.fullmatch(r"INV-\d{11}")] = "INV-11digits"
    out[s.str.fullmatch(r"INV-\d{1,10}")] = "INV-short"
    out[s.str.startswith("RINV")] = "RINV"
    out[s.str.strip() == ""] = "empty"
    return out


def main():
    by_month = []
    inv_fmt = []
    compact = []
    files = sorted(SRC.glob("iowa_*_part*.parquet"))
    for f in files:
        year, part = f.stem.split("_")[1], f.stem.split("part")[-1]
        df = pq.read_table(f, columns=RAW_COLS + ["_raw_row"]).to_pandas()
        d = pd.to_datetime(df["ordered_on"], format="%Y-%m-%d", errors="coerce")
        df["_month"] = d.dt.strftime("%Y-%m").fillna("BAD_DATE")
        df["_part"] = f.stem
        # row hash over the 23 raw fields (identical raw rows -> identical hash)
        h = pd.util.hash_pandas_object(df[RAW_COLS], index=False).astype("uint64")
        num = {c: pd.to_numeric(df[c].str.strip().replace("", np.nan), errors="coerce") for c in NUMERIC}
        # per column x month profile
        for c in RAW_COLS:
            s = df[c]
            empty = s.str.strip() == ""
            g = pd.DataFrame({"month": df["_month"], "empty": empty})
            if c in NUMERIC:
                v = num[c]
                g["unparseable"] = v.isna() & ~empty
                g["zero"] = v == 0
                g["negative"] = v < 0
                g["whole"] = (v == v.round()) & v.notna()
                g["n_valid"] = v.notna()
                g["v"] = v
                agg = g.groupby("month").agg(rows=("empty", "size"), empty=("empty", "sum"),
                                             unparseable=("unparseable", "sum"), zero=("zero", "sum"),
                                             negative=("negative", "sum"), whole=("whole", "sum"),
                                             n_valid=("n_valid", "sum"), min=("v", "min"), max=("v", "max"))
            else:
                agg = g.groupby("month").agg(rows=("empty", "size"), empty=("empty", "sum"))
                for k in ["unparseable", "zero", "negative", "whole", "n_valid", "min", "max"]:
                    agg[k] = np.nan
            agg["column"] = c
            by_month.append(agg.reset_index())
        shp = invoice_shape(df["invoice_id"])
        inv_fmt.append(pd.DataFrame({"month": df["_month"], "shape": shp}).value_counts().rename("rows").reset_index())
        cp = pd.DataFrame({"part": f.stem, "year": int(year), "part_no": int(part), "raw_row": df["_raw_row"].values,
                           "month": df["_month"].values, "date": d.values, "hash": h.values,
                           "invoice_id": df["invoice_id"].values})
        for c in NUMERIC:
            cp[c] = num[c].values
        compact.append(cp)
        print("profiled", f.stem, len(df), flush=True)

    bm = pd.concat(by_month, ignore_index=True)
    bm = bm.groupby(["column", "month"], as_index=False).agg(
        rows=("rows", "sum"), empty=("empty", "sum"), unparseable=("unparseable", "sum"),
        zero=("zero", "sum"), negative=("negative", "sum"), whole=("whole", "sum"), n_valid=("n_valid", "sum"),
        min=("min", "min"), max=("max", "max"))
    bm["whole_share"] = bm["whole"] / bm["n_valid"]
    bm["empty_share"] = bm["empty"] / bm["rows"]
    bm.to_csv(OUT / "iowa_field_by_month.csv", index=False)

    tot = bm.groupby("column").agg(rows=("rows", "sum"), empty=("empty", "sum"), unparseable=("unparseable", "sum"),
                                   zero=("zero", "sum"), negative=("negative", "sum"),
                                   min=("min", "min"), max=("max", "max")).reset_index()
    tot["empty_share"] = tot["empty"] / tot["rows"]
    tot.to_csv(OUT / "iowa_field_profile.csv", index=False)

    pd.concat(inv_fmt).groupby(["month", "shape"], as_index=False)["rows"].sum().to_csv(
        OUT / "iowa_invoice_formats.csv", index=False)

    comp = pd.concat(compact, ignore_index=True)
    comp["invoice_id"] = comp["invoice_id"].astype("category")
    comp["part"] = comp["part"].astype("category")
    comp["month"] = comp["month"].astype("category")
    comp.to_parquet(ROOT / "data" / "interim" / "iowa_compact.parquet", compression="zstd")
    print("compact rows", len(comp))


if __name__ == "__main__":
    main()

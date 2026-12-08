"""Phase 0, Task 2 (Online Retail II, Austin, Amazon): field profiles and checks on the faithful copies.

Writes results/p0/<market>_field_profile.csv, <market>_*.csv checks and <market>_findings.json.
Each finding in the project brief is re-measured here, not trusted.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INT = ROOT / "data" / "interim"
OUT = ROOT / "results" / "p0"
OUT.mkdir(parents=True, exist_ok=True)


def field_profile(df, name, numeric=(), skip=("_raw_row", "_file", "_zip", "_member", "Sheet")):
    rows = []
    for c in df.columns:
        if c in skip:
            continue
        s = df[c]
        rec = {"column": c, "rows": len(s)}
        if s.dtype == object or str(s.dtype) in ("str", "string"):
            st = s.astype(str).str.strip()
            empty = (st == "") | s.isna()
            rec["missing_or_empty_share"] = float(empty.mean())
            rec["distinct"] = int(s.nunique())
            if c in numeric:
                v = pd.to_numeric(s.where(~empty), errors="coerce")
                rec["unparseable"] = int((v.isna() & ~empty).sum())
                rec["zero"] = int((v == 0).sum())
                rec["negative"] = int((v < 0).sum())
                rec["min"], rec["max"] = float(v.min()), float(v.max())
            else:
                top = s[~empty].value_counts().head(3)
                rec["top_values"] = "; ".join(f"{k[:40]}={n}" for k, n in top.items())
        else:
            rec["missing_or_empty_share"] = float(s.isna().mean())
            rec["distinct"] = int(s.nunique())
            if np.issubdtype(s.dtype, np.number):
                rec["zero"] = int((s == 0).sum())
                rec["negative"] = int((s < 0).sum())
                rec["min"], rec["max"] = float(s.min()), float(s.max())
            else:
                rec["min"], rec["max"] = str(s.min()), str(s.max())
        rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT / f"{name}_field_profile.csv", index=False)


# =====================================================================
def online_retail():
    F = {}
    o = pd.read_parquet(INT / "online_retail_ii" / "online_retail_II_raw.parquet")
    F["rows"] = len(o)
    field_profile(o, "online_retail_ii", skip=("_raw_row", "Sheet"))
    o["month"] = o["InvoiceDate"].dt.strftime("%Y-%m")
    inv = o["Invoice"].astype(str)
    o["prefix"] = inv.str.extract(r"^([A-Za-z]*)")[0].replace("", "(digits)")
    F["invoice_prefix_counts"] = o["prefix"].value_counts().to_dict()
    F["invoice_non_6digit_numeric_ids"] = int((~inv.str.fullmatch(r"[A-Z]?\d{6}")).sum())
    F["guest_share"] = float(o["Customer ID"].isna().mean())
    F["guest_lines"] = int(o["Customer ID"].isna().sum())
    F["registered_buyers"] = int(o["Customer ID"].nunique())
    F["sheet_ranges"] = {s: [str(g["InvoiceDate"].min()), str(g["InvoiceDate"].max()), len(g)] for s, g in o.groupby("Sheet")}

    # --- repeats: within sheet vs across sheets
    key = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    o["_dup_in_sheet"] = o.duplicated(key + ["Sheet"], keep="first")
    F["exact_duplicate_rows_within_sheet"] = int(o["_dup_in_sheet"].sum())
    F["exact_duplicate_rows_within_sheet_by_sheet"] = o[o["_dup_in_sheet"]].groupby("Sheet").size().to_dict()
    F["exact_duplicate_rows_ignoring_sheet"] = int(o.duplicated(key, keep="first").sum())
    # overlap: lines (as multiset, after numbering repeats) present in both sheets
    o["_k"] = o.groupby(key + ["Sheet"], dropna=False).cumcount()
    s1 = o[o.Sheet == "Year 2009-2010"]
    s2 = o[o.Sheet == "Year 2010-2011"]
    m = s1.merge(s2, on=key + ["_k"], how="inner", suffixes=("_a", "_b"))
    F["lines_present_in_both_sheets"] = int(len(m))
    ov_lo, ov_hi = s2["InvoiceDate"].min(), s1["InvoiceDate"].max()
    F["overlap_window"] = [str(ov_lo), str(ov_hi)]
    a_in = s1[s1.InvoiceDate >= ov_lo]
    b_in = s2[s2.InvoiceDate <= ov_hi]
    F["rows_in_overlap_window_sheet1"] = int(len(a_in))
    F["rows_in_overlap_window_sheet2"] = int(len(b_in))
    F["overlap_sheet1_rows_matched_in_sheet2"] = int(len(m))
    F["overlap_unmatched_sheet1"] = int(len(a_in) - len(m))
    F["overlap_unmatched_sheet2"] = int(len(b_in) - len(m))

    # --- cancellations / adjustments
    c = o[o.prefix == "C"]
    F["cancel_rows"] = int(len(c))
    F["cancel_rows_negative_qty"] = int((c.Quantity < 0).sum())
    F["cancel_rows_nonneg_qty"] = int((c.Quantity >= 0).sum())
    F["cancel_with_customer_share"] = float(c["Customer ID"].notna().mean())
    F["nonC_negative_qty_rows"] = int(((o.prefix != "C") & (o.Quantity < 0)).sum())
    a = o[o.prefix == "A"]
    a[key].to_csv(OUT / "online_retail_ii_adjustment_rows.csv", index=False)
    F["A_rows"] = len(a)
    F["A_rows_summary"] = a[["Description", "Quantity", "Price"]].astype(str).agg(" | ".join, axis=1).tolist()
    # what are the nonC non-positive qty rows?
    nc = o[(o.prefix != "C") & (o.Quantity <= 0)]
    nc.groupby(["prefix"]).agg(rows=("Quantity", "size"), price_zero=("Price", lambda p: (p == 0).sum()),
                               desc_missing=("Description", lambda d: d.isna().sum())).to_csv(OUT / "online_retail_ii_nonC_negative.csv")
    # cancellations: matched to an earlier sale of the same customer/stockcode with that quantity?
    sales = o[(o.prefix == "(digits)") & (o.Quantity > 0) & o["Customer ID"].notna()]
    cs = c[c["Customer ID"].notna()]
    ks = set(zip(sales["Customer ID"], sales["StockCode"], sales["Quantity"]))
    F["cancel_rows_with_exact_matching_sale_qty"] = int(sum((r.c, r.s, -r.q) in ks for r in
                                                           cs.rename(columns={"Customer ID": "c", "StockCode": "s", "Quantity": "q"})[["c", "s", "q"]].itertuples()))
    F["cancel_rows_with_customer"] = int(len(cs))

    # --- price / quantity
    F["price_zero_rows"] = int((o.Price == 0).sum())
    F["price_negative_rows"] = int((o.Price < 0).sum())
    F["price_zero_rows_by_prefix"] = o[o.Price == 0].groupby("prefix").size().to_dict()
    F["price_negative_rows_desc"] = o[o.Price < 0]["Description"].astype(str).tolist()
    F["price_zero_with_customer_share"] = float(o.loc[o.Price == 0, "Customer ID"].notna().mean())
    F["price_zero_description_missing_share"] = float(o.loc[o.Price == 0, "Description"].isna().mean())
    pos = o[(o.prefix == "(digits)")]
    F["sales_qty_min"], F["sales_qty_max"] = int(pos.Quantity.min()), int(pos.Quantity.max())
    F["sales_price_max"] = float(pos.Price.max())

    # --- non-product stock codes
    sc = o["StockCode"].astype(str)
    prod = sc.str.fullmatch(r"\d{5}[A-Za-z]{0,2}")
    nonprod = o[~prod]
    F["nonproduct_rows"] = int(len(nonprod))
    F["nonproduct_codes_top"] = nonprod["StockCode"].value_counts().head(40).to_dict()
    nonprod.groupby("StockCode").agg(rows=("Quantity", "size"), desc=("Description", lambda d: str(d.dropna().iloc[0]) if d.notna().any() else ""),
                                     price_median=("Price", "median")).sort_values("rows", ascending=False).to_csv(
        OUT / "online_retail_ii_nonproduct_codes.csv")
    # stock code case/whitespace variants
    F["stockcodes_with_lowercase"] = int(o["StockCode"].astype(str).str.contains(r"[a-z]").sum())
    # one description per product code?
    d = o[prod].groupby("StockCode")["Description"].nunique()
    F["product_codes"] = int(len(d))
    F["product_codes_multiple_descriptions"] = int((d > 1).sum())

    # --- order integrity
    g = o.groupby("Invoice").agg(cust=("Customer ID", lambda x: x.nunique(dropna=False)), dates=("InvoiceDate", "nunique"),
                                 countries=("Country", "nunique"), lines=("Quantity", "size"))
    F["invoices"] = int(len(g))
    F["invoices_multi_customer_or_guest_mix"] = int((g.cust > 1).sum())
    F["invoices_multi_datetime"] = int((g.dates > 1).sum())
    F["invoices_multi_country"] = int((g.countries > 1).sum())
    F["median_lines_per_invoice_raw"] = float(g.lines.median())
    # buyer ids reused across countries
    F["customers_in_multiple_countries"] = int((o.dropna(subset=["Customer ID"]).groupby("Customer ID")["Country"].nunique() > 1).sum())
    # timing
    o["dow"] = o["InvoiceDate"].dt.day_name()
    o.groupby("dow").size().to_csv(OUT / "online_retail_ii_weekday.csv")
    F["weekday_rows"] = o.groupby("dow").size().to_dict()
    o.groupby("month").agg(rows=("Quantity", "size"), invoices=("Invoice", "nunique"), guest_share=("Customer ID", lambda x: x.isna().mean()),
                           price_zero=("Price", lambda p: (p == 0).sum()), cancel_rows=("prefix", lambda p: (p == "C").sum())
                           ).to_csv(OUT / "online_retail_ii_by_month.csv")
    # price lists: guests vs registered
    F["price_median_guest_vs_registered"] = o[o.prefix == "(digits)"].groupby(o["Customer ID"].isna())["Price"].median().to_dict()
    json.dump(F, open(OUT / "online_retail_ii_findings.json", "w"), indent=1, default=str)
    print("ORII done")


# =====================================================================
def austin():
    F = {}
    a = pd.read_parquet(INT / "austin" / "austin_po_2021plus_raw.parquet")
    F["rows"] = len(a)
    field_profile(a, "austin", numeric=("quantity", "unit_price", "itm_tot_am"), skip=("_raw_row", "_file"))
    for c in ["quantity", "unit_price", "itm_tot_am"]:
        a[c + "_n"] = pd.to_numeric(a[c].replace("", np.nan), errors="coerce")
    po = a["purchase_order"].str.strip()
    a["prefix"] = po.str.extract(r"^([A-Za-z]+)")[0].fillna("(none)")
    F["po_prefix_counts"] = a["prefix"].value_counts().to_dict()
    F["po_distinct"] = int(po.nunique())
    F["po_format_counts"] = po.str.replace(r"\d", "9", regex=True).value_counts().head(10).to_dict()
    # decode PO: prefix + dept(4) + yy + mmdd + seq(5)
    dec = po.str.extract(r"^(?P<pfx>[A-Za-z]+)(?P<dept>\d{4})(?P<yy>\d{2})(?P<mmdd>\d{4})(?P<seq>\d+)$")
    F["po_decodable_share"] = float(dec["dept"].notna().mean())
    a["po_dept"] = dec["dept"]
    a["award"] = pd.to_datetime(a["award_date"].str.slice(0, 10), errors="coerce")
    F["award_date_unparseable"] = int((a["award"].isna() & (a["award_date"].str.strip() != "")).sum())
    F["award_date_min_max"] = [str(a["award"].min())[:10], str(a["award"].max())[:10]]
    chk = dec.dropna()
    aw = a.loc[chk.index, "award"]
    F["po_date_matches_award_date_share"] = float((("20" + chk["yy"] + "-" + chk["mmdd"].str[:2] + "-" + chk["mmdd"].str[2:]) == aw.dt.strftime("%Y-%m-%d")).mean())
    F["po_dept_codes"] = int(dec["dept"].nunique())
    a.groupby(a["award"].dt.year).agg(lines=("prefix", "size"), orders=("purchase_order", "nunique")).to_csv(OUT / "austin_by_year.csv")
    # amount fields
    F["amount_missing_share"] = float(a["itm_tot_am_n"].isna().mean())
    F["qty_missing_share"] = float(a["quantity_n"].isna().mean())
    F["price_missing_share"] = float(a["unit_price_n"].isna().mean())
    F["qty_and_price_missing_share"] = float((a["quantity_n"].isna() & a["unit_price_n"].isna()).mean())
    F["amount_nonpositive_rows"] = int((a["itm_tot_am_n"] <= 0).sum())
    both = a.dropna(subset=["quantity_n", "unit_price_n", "itm_tot_am_n"])
    F["amount_equals_qty_x_price_share"] = float(((both.quantity_n * both.unit_price_n - both.itm_tot_am_n).abs() < 0.02).mean())
    F["lines_with_all_three"] = int(len(both))
    a.groupby("prefix").agg(lines=("prefix", "size"), orders=("purchase_order", "nunique"), qty_missing=("quantity_n", lambda x: x.isna().mean()),
                            has_master_agreement=("master_agreement", lambda x: (x.str.strip() != "").mean()),
                            max_line=("itm_tot_am_n", "max")).to_csv(OUT / "austin_by_prefix.csv")
    # order totals
    ot = a.groupby(["purchase_order", "prefix"], as_index=False).agg(total=("itm_tot_am_n", "sum"), lines=("prefix", "size"),
                                                                     nmiss=("itm_tot_am_n", lambda x: x.isna().sum()), year=("award", lambda x: x.min().year),
                                                                     dates=("award", "nunique"), vendors=("vendor_code", "nunique"),
                                                                     ma=("master_agreement", lambda x: (x.str.strip() != "").any()))
    F["orders"] = int(len(ot))
    F["orders_multi_date"] = int((ot.dates > 1).sum())
    F["orders_multi_vendor"] = int((ot.vendors > 1).sum())
    F["orders_with_missing_amount_lines"] = int((ot.nmiss > 0).sum())
    ot.groupby("prefix")["total"].describe().to_csv(OUT / "austin_order_totals_by_prefix.csv")
    F["max_order_total_by_prefix"] = ot.groupby("prefix")["total"].max().to_dict()
    F["departments_from_po_code"] = int(a["po_dept"].nunique())
    F["vendors_code"] = int(a["vendor_code"].nunique())
    F["vendors_legal_name"] = int(a["lgl_nm"].nunique())
    F["master_agreements"] = int(a.loc[a.master_agreement.str.strip() != "", "master_agreement"].nunique())
    F["unit_of_measure_top"] = a["unit_of_measure"].value_counts().head(10).to_dict()
    F["data_build_dates"] = a["data_build_date"].unique().tolist()
    F["exact_duplicate_rows"] = int(a.duplicated([c for c in a.columns if not c.endswith("_n") and c not in ("_raw_row", "prefix", "po_dept", "award")], keep="first").sum())
    json.dump(F, open(OUT / "austin_findings.json", "w"), indent=1, default=str)
    print("Austin done")


# =====================================================================
def amazon():
    F = {}
    p = pd.read_parquet(INT / "amazon" / "amazon-purchases.parquet")
    s = pd.read_parquet(INT / "amazon" / "survey.parquet")
    f = pd.read_parquet(INT / "amazon" / "fields.parquet")
    F["purchase_rows"] = len(p)
    F["survey_rows"] = len(s)
    field_profile(p, "amazon_purchases", numeric=("Purchase Price Per Unit", "Quantity"), skip=("_raw_row", "_file"))
    field_profile(s, "amazon_survey", skip=("_raw_row", "_file"))
    p["date"] = pd.to_datetime(p["Order Date"], errors="coerce")
    F["date_unparseable"] = int((p["date"].isna() & (p["Order Date"].str.strip() != "")).sum())
    p["price"] = pd.to_numeric(p["Purchase Price Per Unit"].replace("", np.nan), errors="coerce")
    p["qty"] = pd.to_numeric(p["Quantity"].replace("", np.nan), errors="coerce")
    F["date_min_max"] = [str(p.date.min())[:10], str(p.date.max())[:10]]
    yr = p.groupby(p.date.dt.year).agg(rows=("qty", "size"), households=("Survey ResponseID", "nunique"))
    yr.to_csv(OUT / "amazon_by_year.csv")
    F["by_year"] = yr.to_dict("index")
    F["rows_2018_2022"] = int(p.date.dt.year.between(2018, 2022).sum())
    F["rows_2023_plus"] = int((p.date.dt.year >= 2023).sum())
    F["households_2023"] = int(p.loc[p.date.dt.year == 2023, "Survey ResponseID"].nunique())
    F["price_missing"] = int(p.price.isna().sum())
    F["price_zero_or_neg"] = int((p.price <= 0).sum())
    F["qty_missing"] = int(p.qty.isna().sum())
    F["qty_dist"] = p.qty.value_counts().head(10).to_dict()
    F["qty_gt_1_share"] = float((p.qty > 1).mean())
    F["qty_nonint"] = int((p.qty % 1 != 0).sum())
    F["price_max"] = float(p.price.max())
    F["title_missing_share"] = float((p.Title.str.strip() == "").mean())
    F["asin_missing_share"] = float((p["ASIN/ISBN (Product Code)"].str.strip() == "").mean())
    F["category_missing_share"] = float((p["Category"].str.strip() == "").mean())
    F["asins"] = int(p["ASIN/ISBN (Product Code)"].nunique())
    F["exact_duplicate_rows"] = int(p.duplicated([c for c in p.columns if c not in ("_raw_row", "_file", "date", "price", "qty")], keep="first").sum())
    # survey linkage
    F["survey_households"] = int(s["Survey ResponseID"].nunique())
    F["survey_id_duplicated"] = int(s["Survey ResponseID"].duplicated().sum())
    F["purchase_households"] = int(p["Survey ResponseID"].nunique())
    F["purchase_households_in_survey"] = int(p["Survey ResponseID"].drop_duplicates().isin(s["Survey ResponseID"]).sum())
    F["survey_households_with_purchases"] = int(s["Survey ResponseID"].isin(p["Survey ResponseID"]).sum())
    F["purchases_per_household_median"] = float(p.groupby("Survey ResponseID").size().median())
    F["income_values"] = s["Q-demos-income"].value_counts().to_dict()
    F["hh_size_values"] = s["Q-amazon-use-hh-size"].value_counts().to_dict()
    F["state_top"] = p["Shipping Address State"].value_counts().head(5).to_dict()
    # same household, product, day: multiple rows (no order id)
    k = p.groupby(["Survey ResponseID", "date", "ASIN/ISBN (Product Code)"]).size()
    F["household_day_asin_groups_multi_rows"] = int((k > 1).sum())
    F["household_days"] = int(p.groupby(["Survey ResponseID", "date"]).ngroups)
    # monthly coverage
    p.groupby(p.date.dt.strftime("%Y-%m")).agg(rows=("qty", "size"), households=("Survey ResponseID", "nunique")).to_csv(OUT / "amazon_by_month.csv")
    f.to_csv(OUT / "amazon_fields_listing.csv", index=False)
    json.dump(F, open(OUT / "amazon_findings.json", "w"), indent=1, default=str)
    print("Amazon done")


if __name__ == "__main__":
    online_retail()
    austin()
    amazon()

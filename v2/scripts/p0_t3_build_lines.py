"""Phase 0, Task 3: cleaning rules, verified lines and the waterfall, for all four markets.

Principles (from the project owner's working rules):
  * every rule that removes or sets aside rows follows from a problem found in Task 2 and has a reason rooted in
    how the institution produced the record;
  * nothing is silently dropped: set-aside rows are written to data/lines/<market>/set_aside.parquet with the
    rule that caught them; rows with problems we cannot fix stay in the lines and carry a flag;
  * each raw row gets exactly one disposition (KEPT or the first rule that applies), so
        raw rows - set aside = verified lines     (exactly, per market).

Common line format (market-specific extras allowed):
  market, line_id, order_id, date, buyer, product, quantity, price_paid, posted_price, pack_size,
  channel, product_group, vendor
line_id is an integer that is unique within a market and decodes to the raw row:
  Iowa    year*10^9 + part*10^7 + raw_row in part      (e.g. 2021_0003_000042 -> 2021*10^9 + 3*10^7 + 42)
  others  1-based row position in the raw file (ORII: both sheets in file order)

Run: python scripts/p0_t3_build_lines.py [market ...]      (default: all)
Outputs: data/lines/<market>/lines*.parquet, set_aside.parquet ; results/p0/waterfall.csv, results/p0/cleaning_rules.csv
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INT = ROOT / "data" / "interim"
LINES = ROOT / "data" / "lines"
OUT = ROOT / "results" / "p0"
OUT.mkdir(parents=True, exist_ok=True)

COMMON = ["market", "line_id", "order_id", "date", "buyer", "product", "quantity", "price_paid", "posted_price",
          "pack_size", "channel", "product_group", "vendor"]

RULES = []   # (market, rule_code, order, sentence, reason)


def rule(market, code, order, sentence, reason):
    RULES.append(dict(market=market, rule=code, order=order, rule_text=sentence, reason=reason))


# --------------------------------------------------------------------------------------------------------------
# IOWA
# --------------------------------------------------------------------------------------------------------------
rule("iowa", "repeat_overlap", 1,
     "Set aside a row identical on all 23 fields to a row that sits in an earlier export part.",
     "The state's yearly export is split in parts; in 2021, 2022 and 2025 part 5 is a verbatim copy of the last rows of "
     "part 4 (contiguous block starting at part-5 row 1). The copy is an export artifact, not a second sale.")
rule("iowa", "return_or_reversal", 2,
     "Set aside rows whose invoice number starts RINV or whose bottles are negative (to the returns table).",
     "Returns and reversals are not purchases. RINV and negative bottles describe the same event (11,043 rows each, "
     "11,021 in both); the rest are reversal pairs with the sign on one side only. A return carries no id that links "
     "it to the original sale, so it is kept apart, not netted.")
rule("iowa", "nonpositive_money", 3,
     "Set aside rows with positive bottles but zero or negative dollars.",
     "A purchase with no price cannot enter a price-quantity schedule.")


def build_iowa():
    c = pd.read_parquet(INT / "iowa_compact.parquet")
    for k in ["part", "invoice_id", "month"]:
        c[k] = c[k].astype(str)
    n_raw = len(c)
    c = c.sort_values(["year", "part_no", "raw_row"], kind="stable").reset_index(drop=True)
    c["line_id"] = (c["year"].astype("int64") * 10**9 + c["part_no"].astype("int64") * 10**7 + c["raw_row"].astype("int64"))
    assert c["line_id"].is_unique
    # ---- rule 1: identical to a row in an earlier part
    part_rank = c["year"] * 10 + c["part_no"]
    first_rank = part_rank.groupby(c["hash"]).transform("min")
    c["repeat_overlap"] = part_rank > first_rank
    # same-part repeats are kept and flagged (cannot be an overlap artifact)
    c["repeat_in_part"] = c.duplicated("hash", keep="first") & ~c["repeat_overlap"]
    # ---- rule 2 / 3
    c["is_return"] = c["invoice_id"].str.startswith("RINV") | (c["sales_bottles"] < 0)
    c["nonpos"] = (c["sales_bottles"] > 0) & ~(c["sales_dollars"] > 0)
    c["rule"] = np.select([c["repeat_overlap"], c["is_return"], c["nonpos"]],
                          ["repeat_overlap", "return_or_reversal", "nonpositive_money"], default="")
    # ---- common format
    dt = pd.to_datetime(c["date"])
    out = pd.DataFrame({
        "market": "iowa", "line_id": c["line_id"], "date": dt,
        "buyer": c["store_no"].astype("Int64").astype(str),
        "product": c["item_no"].astype("Int64").astype(str),
        "quantity": c["sales_bottles"],
        "price_paid": np.where(c["sales_bottles"] != 0, c["sales_dollars"] / c["sales_bottles"], np.nan),
        "posted_price": c["state_bottle_retail"],
        "pack_size": c["pack"], "channel": "state_wholesale",
        "product_group": c["category_code"].astype("Int64").astype(str),
        "vendor": c["vendor_number"].astype("Int64").astype(str),
        "invoice_id": c["invoice_id"], "bottle_volume_ml": c["bottle_volume_ml"],
        "state_bottle_cost": c["state_bottle_cost"], "sales_dollars": c["sales_dollars"],
        "county_fips": c["county_fips_code"],
        "flag_repeat_in_part": c["repeat_in_part"],
        "flag_weekend_date": dt.dt.dayofweek >= 5,
        "flag_rounded_money": c["month"] >= "2025-11",
        "flag_new_invoice_format": c["month"] >= "2025-09",
        "rule": c["rule"],
    })
    out["order_id"] = out["buyer"] + "|" + out["date"].dt.strftime("%Y%m%d")
    # order_id for Iowa is the store-day: before Sep 2025 an invoice id is a line, after it is an order
    kept = out[out["rule"] == ""].drop(columns="rule")
    aside = out[out["rule"] != ""]
    d = LINES / "iowa"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.parquet"):
        f.unlink()
    for y, g in kept.groupby(kept["date"].dt.year):
        g.to_parquet(d / f"lines_{y}.parquet", index=False, compression="zstd")
    aside.to_parquet(d / "set_aside.parquet", index=False, compression="zstd")
    steps = [("raw rows", n_raw, 0)]
    return n_raw, aside["rule"].value_counts().to_dict(), len(kept), dict(
        flags={k: int(kept[k].sum()) for k in kept.columns if k.startswith("flag_")})


# --------------------------------------------------------------------------------------------------------------
# ONLINE RETAIL II
# --------------------------------------------------------------------------------------------------------------
rule("online_retail_ii", "sheet_overlap", 1,
     "Set aside the second sheet's copy of the 22,523 lines dated 1-9 Dec 2010 that also sit in the first sheet.",
     "The two yearly sheets were cut with an overlap; every one of the 22,523 lines in the overlap window matches a "
     "line in the other sheet exactly, so the second copy is an extraction artifact.")
rule("online_retail_ii", "bad_debt_adjustment", 2,
     "Set aside invoices starting with A.",
     "They are accounting write-offs ('Adjust bad debt', amounts up to 53,594 GBP), not purchases.")
rule("online_retail_ii", "cancellation", 3,
     "Set aside invoices starting with C (cancellations and credit lines).",
     "A cancellation reverses an earlier sale; it is not a purchase decision. Only 7,573 of 18,744 cancellations "
     "with a customer match an earlier sale of the same customer, product and quantity, so they are not netted.")
rule("online_retail_ii", "stock_adjustment_negative_qty", 4,
     "Set aside non-cancellation lines with negative quantity.",
     "Negative quantity on an ordinary invoice with price 0 is an internal stock write-off, not a sale.")
rule("online_retail_ii", "non_product_code", 5,
     "Set aside lines whose stock code is a fee, carriage, sample, test, adjustment or gift-voucher code.",
     "Postage, carriage, bank charges, discounts, samples, manual entries, Amazon/CRUK fees, test products and "
     "vouchers are charges, not goods bought under a quantity schedule (explicit list in the script).")
rule("online_retail_ii", "zero_price", 6,
     "Set aside remaining lines with price 0.",
     "A zero price on a positive quantity is free stock, a correction or an unpriced entry: 71% of them have no "
     "description and 99% no customer; they carry no schedule information.")


NONPRODUCT = {"POST", "DOT", "M", "C2", "C3", "D", "S", "BANK CHARGES", "ADJUST", "ADJUST2", "AMAZONFEE", "B",
              "CRUK", "TEST001", "TEST002", "GIFT", "PADS"}


def build_orii():
    o = pd.read_parquet(INT / "online_retail_ii" / "online_retail_II_raw.parquet").reset_index(drop=True)
    n_raw = len(o)
    o["line_id"] = np.arange(1, n_raw + 1, dtype="int64")
    inv = o["Invoice"].astype(str)
    prefix = inv.str.extract(r"^([A-Za-z]*)")[0]
    code_up = o["StockCode"].astype(str).str.strip().str.upper()
    # sheet overlap: sheet 2 rows inside the window both sheets cover
    s1_end = o.loc[o.Sheet == "Year 2009-2010", "InvoiceDate"].max()
    s2_start = o.loc[o.Sheet == "Year 2010-2011", "InvoiceDate"].min()
    overlap = (o.Sheet == "Year 2010-2011") & (o.InvoiceDate <= s1_end)
    # prove the rule: window rows in each sheet are identical as multisets
    key = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    a = o[(o.Sheet == "Year 2009-2010") & (o.InvoiceDate >= s2_start)][key].fillna({"Description": "", "Customer ID": -1})
    b = o[overlap][key].fillna({"Description": "", "Customer ID": -1})
    assert len(a) == len(b)
    sa = a.sort_values(key).reset_index(drop=True)
    sb = b.sort_values(key).reset_index(drop=True)
    assert sa.equals(sb), "overlap window is not an exact copy"
    is_nonprod = code_up.isin(NONPRODUCT) | code_up.str.startswith("GIFT_")
    rl = np.select(
        [overlap, prefix == "A", prefix == "C", o["Quantity"] < 0, is_nonprod, o["Price"] == 0],
        ["sheet_overlap", "bad_debt_adjustment", "cancellation", "stock_adjustment_negative_qty",
         "non_product_code", "zero_price"], default="")
    dup_in_sheet = o.duplicated(key + ["Sheet"], keep="first")
    # case variants of a code: record how many raw codes the upper-casing merges
    raw_codes = o["StockCode"].astype(str).str.strip()
    merged = pd.DataFrame({"raw": raw_codes, "up": code_up}).drop_duplicates().groupby("up")["raw"].nunique()
    inv_dt = o.groupby("Invoice")["InvoiceDate"].transform("min")
    out = pd.DataFrame({
        "market": "online_retail_ii", "line_id": o["line_id"], "order_id": inv,
        "date": o["InvoiceDate"].dt.normalize(),
        "buyer": o["Customer ID"].map(lambda x: "" if pd.isna(x) else f"{int(x)}").replace("", pd.NA),
        "product": code_up, "quantity": o["Quantity"].astype(float), "price_paid": o["Price"].astype(float),
        "posted_price": np.nan, "pack_size": np.nan,
        "channel": np.where(o["Customer ID"].isna(), "guest_list", "registered_list"),
        "product_group": pd.NA, "vendor": pd.NA,
        "invoice_datetime": o["InvoiceDate"], "invoice_first_datetime": inv_dt,
        "stock_code_raw": raw_codes, "description": o["Description"], "country": o["Country"], "sheet": o["Sheet"],
        "flag_exact_repeat_in_sheet": dup_in_sheet,
        "flag_invoice_multi_timestamp": o.groupby("Invoice")["InvoiceDate"].transform("nunique") > 1,
        "flag_code_case_variant": code_up.map(merged) > 1,
        "rule": rl})
    kept = out[out["rule"] == ""].drop(columns="rule")
    aside = out[out["rule"] != ""]
    d = LINES / "online_retail_ii"
    d.mkdir(parents=True, exist_ok=True)
    kept.to_parquet(d / "lines.parquet", index=False, compression="zstd")
    aside.to_parquet(d / "set_aside.parquet", index=False, compression="zstd")
    return n_raw, aside["rule"].value_counts().to_dict(), len(kept), dict(
        flags={k: int(kept[k].sum()) for k in kept.columns if k.startswith("flag_")},
        codes_merged_by_uppercasing=int((merged > 1).sum()))


# --------------------------------------------------------------------------------------------------------------
# AUSTIN
# --------------------------------------------------------------------------------------------------------------
# No rule removes Austin rows: the raw file is already one clean table of 68,546 lines (checked in Task 2: single
# date and vendor per order, no non-positive amounts). The problems are flagged, not removed.


def build_austin():
    a = pd.read_parquet(INT / "austin" / "austin_po_2021plus_raw.parquet")
    n_raw = len(a)
    for c in ["quantity", "unit_price", "itm_tot_am"]:
        a[c + "_n"] = pd.to_numeric(a[c].str.strip().replace("", np.nan), errors="coerce")
    po = a["purchase_order"].str.strip()
    prefix = po.str.extract(r"^([A-Za-z]+)")[0]
    dept = po.str.extract(r"^[A-Za-z]+(\d{4})")[0]
    standard = po.str.fullmatch(r"[A-Za-z]+\d{4}\d{2}\d{4}\d+")
    amount_only = a["unit_of_measure"].str.strip().eq("") & (a["quantity_n"] == 0)
    key_cols = [c for c in a.columns if c not in ("_raw_row", "_file") and not c.endswith("_n")]
    out = pd.DataFrame({
        "market": "austin", "line_id": a["_raw_row"].astype("int64"), "order_id": po,
        "date": pd.to_datetime(a["award_date"].str.slice(0, 10)),
        "buyer": dept, "product": a["commodity"].str.strip(),
        "quantity": a["quantity_n"].where(~amount_only), "price_paid": a["unit_price_n"].where(~amount_only),
        "posted_price": np.nan, "pack_size": np.nan, "channel": prefix,
        "product_group": a["commodity"].str.strip(), "vendor": a["vendor_code"].str.strip(),
        "amount": a["itm_tot_am_n"], "commodity_description": a["commodity_description"],
        "unit_of_measure": a["unit_of_measure"].str.strip(), "master_agreement": a["master_agreement"].str.strip(),
        "contract_name": a["contract_name"], "vendor_name": a["lgl_nm"],
        "flag_amount_only": amount_only, "flag_nonstandard_po_format": ~standard,
        "flag_exact_repeat_row": a.duplicated(key_cols, keep="first")})
    d = LINES / "austin"
    d.mkdir(parents=True, exist_ok=True)
    out.to_parquet(d / "lines.parquet", index=False, compression="zstd")
    out.iloc[0:0].to_parquet(d / "set_aside.parquet", index=False)
    return n_raw, {}, len(out), dict(flags={k: int(out[k].sum()) for k in out.columns if k.startswith("flag_")})


rule("austin", "(none)", 0, "No Austin row is removed.",
     "The raw table has one date and one vendor per order and no non-positive amount. Amount-only lines (quantity coded 0, "
     "empty unit of measure, 54.6% of lines) keep their amount; their quantity and unit price are set to missing, not 0, "
     "and they are flagged. Exact repeated rows (10) are kept and flagged: lines of one order can be identical.")


# --------------------------------------------------------------------------------------------------------------
# AMAZON
# --------------------------------------------------------------------------------------------------------------
rule("amazon", "no_product_id", 1, "Set aside purchases with no ASIN/ISBN.",
     "Without a product code a purchase cannot be placed in a product line or a pack family.")


def build_amazon():
    p = pd.read_parquet(INT / "amazon" / "amazon-purchases.parquet")
    n_raw = len(p)
    asin = p["ASIN/ISBN (Product Code)"].str.strip()
    date = pd.to_datetime(p["Order Date"])
    rl = np.where(asin == "", "no_product_id", "")
    key_cols = [c for c in p.columns if c not in ("_raw_row", "_file")]
    out = pd.DataFrame({
        "market": "amazon", "line_id": p["_raw_row"].astype("int64"),
        "order_id": p["Survey ResponseID"].str.strip() + "|" + date.dt.strftime("%Y%m%d"),
        "date": date, "buyer": p["Survey ResponseID"].str.strip(), "product": asin,
        "quantity": pd.to_numeric(p["Quantity"]), "price_paid": pd.to_numeric(p["Purchase Price Per Unit"]),
        "posted_price": np.nan, "pack_size": np.nan, "channel": "amazon_marketplace",
        "product_group": p["Category"].str.strip().replace("", pd.NA), "vendor": pd.NA,
        "title": p["Title"], "ship_state": p["Shipping Address State"],
        "flag_exact_repeat_row": p.duplicated(key_cols, keep="first"),
        "flag_no_title": p["Title"].str.strip().eq(""),
        "flag_outside_release_window": date.dt.year > 2022,
        "rule": rl})
    kept = out[out["rule"] == ""].drop(columns="rule")
    aside = out[out["rule"] != ""]
    d = LINES / "amazon"
    d.mkdir(parents=True, exist_ok=True)
    kept.to_parquet(d / "lines.parquet", index=False, compression="zstd")
    aside.to_parquet(d / "set_aside.parquet", index=False, compression="zstd")
    return n_raw, aside["rule"].value_counts().to_dict(), len(kept), dict(
        flags={k: int(kept[k].sum()) for k in kept.columns if k.startswith("flag_")})


rule("amazon", "(none) flags", 0,
     "Rows after 2022, rows with no title, and exact repeated rows stay in the lines, flagged.",
     "The public release covers 2018-2022 (2023: 39,923 purchases, 2024: 1) so later rows are flagged, not used for testing. "
     "There is no order id, so two identical rows on one day may be two real purchases: not removed. A missing title only "
     "matters for pack parsing (Task 6).")

BUILDERS = {"iowa": build_iowa, "online_retail_ii": build_orii, "austin": build_austin, "amazon": build_amazon}


def main(markets):
    wf = []
    flags = {}
    for m in markets:
        n_raw, aside, n_kept, info = BUILDERS[m]()
        order = {r["rule"]: r["order"] for r in RULES if r["market"] == m}
        wf.append(dict(market=m, step="raw rows", rule="", rows_removed=0, rows_remaining=n_raw, reason="as read"))
        rem = n_raw
        for code in sorted(aside, key=lambda k: order.get(k, 99)):
            rem -= aside[code]
            reason = next(r["reason"] for r in RULES if r["market"] == m and r["rule"] == code)
            wf.append(dict(market=m, step=f"set aside: {code}", rule=code, rows_removed=aside[code], rows_remaining=rem, reason=reason))
        assert rem == n_kept, (m, rem, n_kept)
        wf.append(dict(market=m, step="verified lines", rule="", rows_removed=0, rows_remaining=n_kept, reason="kept"))
        flags[m] = info
        print(m, "raw", n_raw, "set aside", aside, "verified", n_kept, info, flush=True)
    path = OUT / "waterfall.csv"
    new = pd.DataFrame(wf)
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["market"].isin(markets)], new], ignore_index=True)
    new.to_csv(path, index=False)
    pd.DataFrame(RULES).to_csv(OUT / "cleaning_rules.csv", index=False)
    json.dump(flags, open(OUT / "lines_flags.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or list(BUILDERS))

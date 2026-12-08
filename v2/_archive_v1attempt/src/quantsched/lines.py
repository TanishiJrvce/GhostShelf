"""Pipeline layer 2: verified lines, one row per purchase line, in a common schema, with a cleaning waterfall.

Every market's builder starts from the raw row count and records each step that removes or sets aside rows,
so the waterfall reconciles exactly: raw rows = kept lines + every removed or set-aside count.
The rules come from the Phase 0 profiles (docs/data_cards/<market>.md explains each one).

Common columns (missing where a market has no such field):
  market, line_id, order_id, date, buyer_id, product_id, quantity, unit_price_paid, posted_price,
  pack_size, channel, product_group, vendor, flag_price_rounded
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
LINES = ROOT / "data" / "lines"
P0 = ROOT / "results" / "p0"


class Waterfall:
    """Records each cleaning step: rows before, rows removed, rows after, and why."""

    def __init__(self, market: str, raw_rows: int):
        self.market = market
        self.rows = [{"step": "raw rows", "removed": 0, "remaining": raw_rows, "reason": "as downloaded"}]

    def step(self, name: str, removed: int, reason: str):
        remaining = self.rows[-1]["remaining"] - removed
        self.rows.append({"step": name, "removed": int(removed), "remaining": int(remaining), "reason": reason})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows).assign(market=self.market)


# ---------------------------------------------------------------- Iowa
IOWA_KEY = ["invoice_id", "ordered_on", "store_no", "store_name", "store_address", "store_city", "store_zip_code",
            "county_fips_code", "county_name", "category_code", "category_name", "vendor_number", "vendor_name",
            "item_no", "im_desc", "pack", "bottle_volume_ml", "state_bottle_cost", "state_bottle_retail",
            "sales_bottles", "sales_dollars", "sales_liters", "sales_gallons"]
IOWA_ROUNDED_FROM = "2025-11-01"   # money and volume fields are published as whole numbers from here on


def build_iowa(years=range(2021, 2026)):
    out_dir = LINES / "iowa"
    out_dir.mkdir(parents=True, exist_ok=True)
    falls, returns = [], []
    for year in years:
        d = pd.read_parquet(INTERIM / "iowa" / f"raw_{year}.parquet")
        w = Waterfall(f"iowa_{year}", len(d))
        # 1. export artifact: the last part file repeats the tail of the one before it
        h = pd.util.hash_pandas_object(d[IOWA_KEY], index=False)
        first_file = d.groupby(h.values)["source_file"].transform("min")
        cross = (d["source_file"] != first_file).to_numpy()
        d = d[~cross]
        w.step("cross-part duplicates", cross.sum(), "a row repeated exactly in a later part file of the same year (download pagination)")
        # 2. returns are not purchases: set aside
        bottles = pd.to_numeric(d["sales_bottles"], errors="coerce")
        ret = (d["invoice_id"].str.startswith("RINV")) | (bottles < 0)
        returns.append(d[ret].assign(year=year))
        d = d[~ret]
        w.step("returns set aside", ret.sum(), "RINV invoices / negative bottles; kept in a separate returns table")
        bottles = pd.to_numeric(d["sales_bottles"], errors="coerce")
        dollars = pd.to_numeric(d["sales_dollars"], errors="coerce")
        bad = (bottles.isna() | (bottles <= 0) | dollars.isna() | (dollars <= 0)).to_numpy()
        d, bottles, dollars = d[~bad], bottles[~bad], dollars[~bad]
        w.step("zero or unparseable quantity/value", bad.sum(), "no bottles or no dollars")
        rounded = (d["ordered_on"] >= IOWA_ROUNDED_FROM).to_numpy()
        posted = pd.to_numeric(d["state_bottle_retail"], errors="coerce")
        out = pd.DataFrame({
            "market": "iowa",
            # from September 2025 invoice_id names a whole order, so the line id is year + row position
            "line_id": [f"{year}:{i}" for i in range(len(d))],
            "order_id": (d["store_no"] + "|" + d["ordered_on"]).to_numpy(),
            "invoice_id": d["invoice_id"].to_numpy(),
            "date": pd.to_datetime(d["ordered_on"]).to_numpy(),
            "buyer_id": d["store_no"].to_numpy(),
            "product_id": d["item_no"].to_numpy(),
            "quantity": bottles.to_numpy(),
            "unit_price_paid": (dollars / bottles).to_numpy(),
            "posted_price": posted.where(~rounded).to_numpy(),
            "pack_size": pd.to_numeric(d["pack"]).to_numpy(),
            "bottle_volume_ml": pd.to_numeric(d["bottle_volume_ml"]).to_numpy(),
            "channel": "state",
            "product_group": d["category_name"].to_numpy(),
            "vendor": d["vendor_name"].to_numpy(),
            "store_city": d["store_city"].to_numpy(),
            "county": d["county_name"].to_numpy(),
            "flag_price_rounded": rounded,
        })
        out.to_parquet(out_dir / f"lines_{year}.parquet", index=False)
        w.step("verified lines", 0, f"written to data/lines/iowa/lines_{year}.parquet ({len(out):,} rows)")
        falls.append(w.frame())
    pd.concat(returns).to_parquet(out_dir / "returns.parquet", index=False)
    return pd.concat(falls, ignore_index=True)


# ---------------------------------------------------------------- Online Retail II
ORII_NON_PRODUCT = r"^(POST|DOT|M|C2|D|S|BANK CHARGES|ADJUST|ADJUST2|AMAZONFEE|PADS|B|CRUK|TEST001|TEST002|m)$"


def build_orii():
    d = pd.read_parquet(RAW / "online_retail_ii" / "online_retail_II_raw.parquet")
    w = Waterfall("online_retail_ii", len(d))
    # 1. the two yearly sheets overlap on 1-9 December 2010: keep the first sheet's copy
    sheets = sorted(d["Sheet"].unique())
    in_first = set(d.loc[d["Sheet"] == sheets[0], "Invoice"])
    overlap = ((d["Sheet"] == sheets[1]) & d["Invoice"].isin(in_first)).to_numpy()
    d = d[~overlap]
    w.step("sheet overlap", overlap.sum(), "invoices of 1-9 Dec 2010 present in both yearly sheets; second copy dropped")
    # 2. cancellations and bad-debt adjustments are not purchases
    canc = d["Invoice"].str.startswith("C").to_numpy()
    d[canc].to_parquet(LINES / "online_retail_ii_cancellations.parquet", index=False)
    d = d[~canc]
    w.step("cancellations set aside", canc.sum(), "invoice numbers starting with C; kept in a separate table")
    adj = d["Invoice"].str.startswith("A").to_numpy()
    d = d[~adj]
    w.step("bad-debt adjustments", adj.sum(), "invoice numbers starting with A")
    # 3. non-product lines: postage, carriage, manual, fees, samples, gift vouchers, discounts
    nonprod = (d["StockCode"].str.match(ORII_NON_PRODUCT) | d["StockCode"].str.startswith("gift_")
               | d["StockCode"].str.startswith("DCGS") | ~d["StockCode"].str.match(r"^\d")).to_numpy()
    d = d[~nonprod]
    w.step("non-product codes", nonprod.sum(), "postage, carriage, manual, bank and Amazon fees, samples, vouchers, other non-catalogue codes")
    # 4. lines without a positive quantity and price (stock write-offs, damages, free items)
    bad = ((d["Quantity"] <= 0) | (d["Price"] <= 0)).to_numpy()
    d = d[~bad]
    w.step("non-positive quantity or price", bad.sum(), "write-offs and zero-priced lines outside cancellations")
    reg = d["Customer ID"].notna()
    dup = d.drop(columns="Sheet").duplicated(keep=False).to_numpy()
    out = pd.DataFrame({
        "market": "online_retail_ii",
        "line_id": np.arange(len(d)),
        "order_id": d["Invoice"].to_numpy(),
        "date": d["InvoiceDate"].to_numpy(),
        "buyer_id": d["Customer ID"].map(lambda x: f"{int(x)}" if pd.notna(x) else None).to_numpy(),
        "product_id": d["StockCode"].str.upper().to_numpy(),
        "quantity": d["Quantity"].astype(float).to_numpy(),
        "unit_price_paid": d["Price"].to_numpy(),
        "posted_price": np.nan,
        "pack_size": np.nan,
        "channel": np.where(reg, "registered", "guest"),
        "product_group": None,
        "vendor": "seller",
        "description": d["Description"].to_numpy(),
        "country": d["Country"].to_numpy(),
        "flag_identical_line": dup,
        "flag_price_rounded": False,
    })
    out.to_parquet(LINES / "online_retail_ii.parquet", index=False)
    w.step("verified lines", 0, f"written to data/lines/online_retail_ii.parquet ({len(out):,} rows; identical lines kept and flagged)")
    return w.frame()


# ---------------------------------------------------------------- Austin
def build_austin():
    d = pd.read_csv(RAW / "austin" / "austin_po_2021plus_raw.csv", dtype=str, keep_default_na=False)
    w = Waterfall("austin", len(d))
    dup = d.duplicated().to_numpy()
    d = d[~dup]
    w.step("exact duplicate rows", dup.sum(), "identical in every field including the build date")
    amt = pd.to_numeric(d["itm_tot_am"], errors="coerce")
    bad = (amt.isna() | (amt <= 0)).to_numpy()
    d, amt = d[~bad], amt[~bad]
    w.step("missing or non-positive amount", bad.sum(), "line total absent or not positive")
    qty = pd.to_numeric(d["quantity"], errors="coerce")
    price = pd.to_numeric(d["unit_price"], errors="coerce")
    amount_only = (qty.fillna(0) <= 0) | (price.fillna(0) <= 0)
    po = d["purchase_order"]
    date = pd.to_datetime(d["award_date"].str[:10])
    out = pd.DataFrame({
        "market": "austin",
        "line_id": np.arange(len(d)),
        "order_id": po.to_numpy(),
        "date": date.to_numpy(),
        "buyer_id": po.str[2:6].to_numpy(),               # department code embedded in the order number
        "product_id": d["commodity"].to_numpy(),
        "quantity": qty.where(~amount_only).to_numpy(),
        "unit_price_paid": price.where(~amount_only).to_numpy(),
        "posted_price": np.nan,
        "pack_size": np.nan,
        "channel": po.str[:2].to_numpy(),                 # PO department purchase, CT central purchase order, DO delivery order on a master agreement
        "product_group": d["commodity_description"].to_numpy(),
        "vendor": d["vendor_code"].to_numpy(),
        "line_amount": amt.to_numpy(),
        "master_agreement": d["master_agreement"].replace("", None).to_numpy(),
        "contract_name": d["contract_name"].to_numpy(),
        "uom": d["unit_of_measure"].replace("", None).to_numpy(),
        "fiscal_year": (date.dt.year + (date.dt.month >= 10)).to_numpy(),
        "flag_amount_only": amount_only.to_numpy(),
        "flag_price_rounded": False,
    })
    out.to_parquet(LINES / "austin.parquet", index=False)
    w.step("verified lines", 0, f"written to data/lines/austin.parquet ({len(out):,} rows; {int(amount_only.sum()):,} amount-only lines kept and flagged)")
    return w.frame()


# ---------------------------------------------------------------- Amazon
def build_amazon():
    d = pd.read_csv(RAW / "amazon" / "amazon-purchases.csv", dtype=str, keep_default_na=False)
    w = Waterfall("amazon", len(d))
    asin = d["ASIN/ISBN (Product Code)"].str.strip()
    miss = (asin == "").to_numpy()
    d = d[~miss]
    w.step("missing product code", miss.sum(), "no ASIN/ISBN")
    qty = pd.to_numeric(d["Quantity"], errors="coerce")
    price = pd.to_numeric(d["Purchase Price Per Unit"], errors="coerce")
    date = pd.to_datetime(d["Order Date"], errors="coerce")
    bad = (qty.isna() | (qty <= 0) | price.isna() | (price <= 0) | date.isna()).to_numpy()
    d, qty, price, date = d[~bad], qty[~bad], price[~bad], date[~bad]
    w.step("non-positive or unparseable quantity, price or date", bad.sum(), "includes zero-priced items (gift cards, free items)")
    out = pd.DataFrame({
        "market": "amazon",
        "line_id": np.arange(len(d)),
        "order_id": (d["Survey ResponseID"] + "|" + d["Order Date"]).to_numpy(),   # no order number: household x day
        "date": date.to_numpy(),
        "buyer_id": d["Survey ResponseID"].to_numpy(),
        "product_id": d["ASIN/ISBN (Product Code)"].str.strip().to_numpy(),
        "quantity": qty.to_numpy(),
        "unit_price_paid": price.to_numpy(),
        "posted_price": np.nan,
        "pack_size": np.nan,                                  # parsed from titles in pack_families.py
        "channel": "amazon",
        "product_group": d["Category"].replace("", None).to_numpy(),
        "vendor": None,
        "title": d["Title"].to_numpy(),
        "ship_state": d["Shipping Address State"].replace("", None).to_numpy(),
        "flag_release_window": ((date >= "2018-01-01") & (date < "2023-01-01")).to_numpy(),
        "flag_price_rounded": False,
    })
    out.to_parquet(LINES / "amazon.parquet", index=False)
    w.step("verified lines", 0, f"written to data/lines/amazon.parquet ({len(out):,} rows; outside 2018-2022 kept and flagged)")
    return w.frame()


def build_all():
    LINES.mkdir(parents=True, exist_ok=True)
    P0.mkdir(parents=True, exist_ok=True)
    frames = [build_orii(), build_austin(), build_amazon(), build_iowa()]
    wf = pd.concat(frames, ignore_index=True)
    wf.to_csv(P0 / "waterfall.csv", index=False)
    return wf

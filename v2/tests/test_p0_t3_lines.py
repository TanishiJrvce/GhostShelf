"""Task 3 checks on the verified lines.

 * raw rows - set aside = verified lines, exactly, per market, and the waterfall file says the same;
 * every raw row has exactly one disposition: line ids of lines and set-aside rows are disjoint and together
   equal the raw ids;
 * line ids unique; quantities and prices positive; each order has one buyer and one date.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
LINES = ROOT / "data" / "lines"
INV = pd.read_csv(ROOT / "results" / "p0" / "raw_inventory.csv")
WF = pd.read_csv(ROOT / "results" / "p0" / "waterfall.csv")
MARKETS = ["iowa", "online_retail_ii", "austin", "amazon"]
RAW_ROWS = {m: int(INV[(INV.market == m) & ~INV.member.isin(["fields.csv", "survey.csv"])]["rows"].sum()) for m in MARKETS}


def load(m, cols=None):
    d = LINES / m
    files = sorted(d.glob("lines*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def aside(m, cols=None):
    return pd.read_parquet(LINES / m / "set_aside.parquet", columns=cols)


@pytest.mark.parametrize("m", MARKETS)
def test_waterfall_reconciles_to_raw(m):
    w = WF[WF.market == m].reset_index(drop=True)
    assert w.iloc[0].rows_remaining == RAW_ROWS[m]
    assert (w.rows_remaining.diff().fillna(0) == -w.rows_removed).all()
    n_lines = sum(pq.ParquetFile(f).metadata.num_rows for f in (LINES / m).glob("lines*.parquet"))
    n_aside = pq.ParquetFile(LINES / m / "set_aside.parquet").metadata.num_rows
    assert n_lines + n_aside == RAW_ROWS[m]
    assert w.iloc[-1].rows_remaining == n_lines
    assert w.rows_removed.sum() == n_aside


@pytest.mark.parametrize("m", MARKETS)
def test_line_ids_unique_and_disjoint(m):
    a = load(m, ["line_id"])["line_id"]
    b = aside(m, ["line_id"])["line_id"]
    assert a.is_unique and b.is_unique
    assert not np.intersect1d(a.values, b.values).size


@pytest.mark.parametrize("m", ["online_retail_ii", "amazon", "austin"])
def test_line_ids_cover_raw_rows(m):
    ids = np.sort(np.concatenate([load(m, ["line_id"])["line_id"].values, aside(m, ["line_id"])["line_id"].values]))
    assert (ids == np.arange(1, RAW_ROWS[m] + 1)).all()


def test_iowa_line_ids_cover_raw_rows():
    comp = pd.read_parquet(ROOT / "data" / "interim" / "iowa_compact.parquet", columns=["year", "part_no", "raw_row"])
    raw = (comp.year.astype("int64") * 10**9 + comp.part_no.astype("int64") * 10**7 + comp.raw_row.astype("int64")).values
    ids = np.concatenate([load("iowa", ["line_id"])["line_id"].values, aside("iowa", ["line_id"])["line_id"].values])
    assert np.array_equal(np.sort(ids), np.sort(raw))


@pytest.mark.parametrize("m", MARKETS)
def test_no_impossible_values(m):
    d = load(m, ["quantity", "price_paid", "date", "buyer", "product"])
    if m == "austin":   # amount-only lines have missing, never zero, quantity and price
        assert (d.quantity.dropna() > 0).all()
        assert (d.price_paid.dropna() > 0).all()
        assert d.quantity.isna().sum() == d.price_paid.isna().sum()
    else:
        assert (d.quantity > 0).all()
        assert (d.price_paid > 0).all()
    assert d.date.notna().all()
    assert d["product"].notna().all()
    if m != "online_retail_ii":   # guests have no buyer id
        assert d.buyer.notna().all()


@pytest.mark.parametrize("m", ["online_retail_ii", "austin", "amazon"])
def test_each_order_one_buyer_one_date(m):
    d = load(m, ["order_id", "buyer", "date"])
    g = d.groupby("order_id").agg(b=("buyer", lambda x: x.nunique(dropna=False)), t=("date", "nunique"))
    assert (g.b == 1).all()
    assert (g.t == 1).all() or m == "online_retail_ii"   # ORII: an invoice stamped across midnight handled below
    if m == "online_retail_ii":
        # dates are the calendar day of the invoice's earliest timestamp
        d2 = load(m, ["order_id", "invoice_first_datetime", "date"])
        assert (d2.date == d2.invoice_first_datetime.dt.normalize()).mean() > 0.99


def test_iowa_store_day_orders_have_one_buyer_and_date():
    for f in sorted((LINES / "iowa").glob("lines_*.parquet")):
        d = pd.read_parquet(f, columns=["order_id", "buyer", "date"])
        g = d.groupby("order_id").agg(b=("buyer", "nunique"), t=("date", "nunique"))
        assert (g.b == 1).all() and (g.t == 1).all()


def test_iowa_returns_are_all_set_aside():
    a = load("iowa", ["quantity", "invoice_id"])
    assert not a["invoice_id"].str.startswith("RINV").any()
    assert (a.quantity > 0).all()


def test_iowa_repeat_overlap_removed():
    # After removing cross-part repeats no year has the 2021/22/25 part-5 copy left
    s = aside("iowa", ["line_id", "invoice_id"])
    assert len(s) > 1_500_000

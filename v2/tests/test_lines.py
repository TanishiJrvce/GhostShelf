"""Layer 2 tests: verified lines are internally consistent and reconcile to the raw files.

Run after scripts/p0_build_lines.py:  python -m pytest tests/test_lines.py -q
"""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
LINES = ROOT / "data" / "lines"
WF = pd.read_csv(ROOT / "results" / "p0" / "waterfall.csv")


def lines(market):
    if market.startswith("iowa_"):
        return pd.read_parquet(LINES / "iowa" / f"lines_{market[5:]}.parquet")
    return pd.read_parquet(LINES / f"{market}.parquet")


@pytest.mark.parametrize("market", sorted(WF["market"].unique()))
def test_waterfall_reconciles(market):
    w = WF[WF["market"] == market]
    raw = int(w.iloc[0]["remaining"])
    assert raw - int(w["removed"].sum()) == int(w.iloc[-1]["remaining"]) == len(lines(market))


def test_raw_counts_match_source():
    counts = json.loads((ROOT / "data" / "interim" / "iowa" / "raw_row_counts.json").read_text())
    for year, files in counts.items():
        raw = WF[(WF["market"] == f"iowa_{year}") & (WF["step"] == "raw rows")]["remaining"].iloc[0]
        assert raw == sum(files.values())
    raw_orii = len(pd.read_parquet(ROOT / "data" / "raw" / "online_retail_ii" / "online_retail_II_raw.parquet"))
    assert WF[(WF["market"] == "online_retail_ii") & (WF["step"] == "raw rows")]["remaining"].iloc[0] == raw_orii


@pytest.mark.parametrize("market", sorted(WF["market"].unique()))
def test_lines_are_valid(market):
    d = lines(market)
    assert d["line_id"].is_unique
    q, p = d["quantity"].dropna(), d["unit_price_paid"].dropna()
    assert (q > 0).all() and (p > 0).all()
    assert d["order_id"].notna().all() and d["date"].notna().all() and d["product_id"].notna().all()


@pytest.mark.parametrize("year", range(2021, 2026))
def test_iowa_orders_are_store_days(year):
    d = lines(f"iowa_{year}")
    g = d.groupby("order_id")[["buyer_id", "date"]].nunique()
    assert (g == 1).all().all()
    assert (d["date"].dt.year == year).all()
    assert d["posted_price"].isna()[d["flag_price_rounded"]].all()


def test_iowa_no_duplicate_lines_left():
    """After removing the part-file repeats, no two lines share every field (2021-2022 had ~15% repeats)."""
    for year in (2021, 2022):
        d = lines(f"iowa_{year}").drop(columns="line_id")
        assert d.duplicated().sum() < 0.001 * len(d)


def test_orii_overlap_rows_were_true_copies():
    raw = pd.read_parquet(ROOT / "data" / "raw" / "online_retail_ii" / "online_retail_II_raw.parquet")
    s1, s2 = sorted(raw["Sheet"].unique())
    a = raw[raw["Sheet"] == s1].drop(columns="Sheet")
    b = raw[(raw["Sheet"] == s2) & raw["Invoice"].isin(set(a["Invoice"]))].drop(columns="Sheet")
    merged = b.merge(a.drop_duplicates(), how="left", indicator=True)
    assert (merged["_merge"] == "both").all()


def test_austin_channels():
    d = lines("austin")
    tot = d.groupby("order_id").agg(ch=("channel", "first"), amt=("line_amount", "sum"), ma=("master_agreement", "first"))
    assert set(tot["ch"]) == {"PO", "CT", "DO"}
    assert (tot.loc[tot["ch"] == "PO", "amt"] <= 5000.005).all()          # department purchases stay at or below $5,000
    assert tot.loc[tot["ch"] == "DO", "ma"].notna().all()                 # delivery orders always cite a master agreement
    assert tot.loc[tot["ch"] != "DO", "ma"].isna().all()

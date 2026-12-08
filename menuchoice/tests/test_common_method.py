"""Regression test: the ported common methodology reproduces the original paper on Online Retail II A0.
Reference values from the original study's out/elasticity_models_v2.csv and heterogeneity_v2.csv.
(Slow: about two minutes; the LightGBM comparison is skipped here.)"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import common_method as cm  # noqa: E402  (loads pyarrow before anything else)
from menuchoice.adapters import online_retail  # noqa: E402
from menuchoice.categories import product_categories  # noqa: E402
from menuchoice.versions import build_versions  # noqa: E402

import pandas as pd  # noqa: E402

PAPER_W = {"W1": -2.0002, "W2": -1.2377, "W3": -1.2642, "W4": -2.0637, "W5": -1.5718, "W6": -0.4344, "W7": -1.0013}
PAPER_WALD = {"category": 75.9744, "period": 185.3061, "is_q4": 539.5934, "seg_T6": 582.3157,
              "seg_T10": 516.8509, "seg_T20": 386.3079, "home_market": 58.7369}
PAPER_SEG_T10 = {"Guest": -0.6421, "Retail-like": -0.6483, "Wholesale-like": -2.2026, "New/Unclassified": -1.2473}


@pytest.fixture(scope="module")
def slopes():
    std = online_retail.to_standard(online_retail.clean(online_retail.load_raw(
        ROOT / "data" / "raw" / "online_retail_II_raw.parquet"))[0])
    std["category"] = std["product_id"].map(product_categories(std))
    a0 = build_versions(std)["A0"]
    a0["category"] = a0["product_id"].map(std.groupby("product_id")["category"].first())
    s, _, _, _ = cm.run_protocol(a0, std[~std["is_dup"]], pd.Timestamp("2010-12-01"), "online_retail_ii",
                                 home_market="United Kingdom", with_prediction=False)
    return s


def test_price_definitions_match_paper(slopes):
    for w, b in PAPER_W.items():
        got = slopes[slopes["spec"].str.startswith(w + " ")]["beta"].iloc[0]
        assert got == pytest.approx(b, abs=5e-4), w


def test_wald_tests_match_paper(slopes):
    for col, stat in PAPER_WALD.items():
        row = slopes[(slopes.get("group_col") == col) & slopes["spec"].str.contains("Wald")]
        assert float(row["wald_stat"].iloc[0]) == pytest.approx(stat, rel=1e-3), col


def test_segment_slopes_match_paper(slopes):
    for g, b in PAPER_SEG_T10.items():
        got = slopes[slopes["spec"] == f"L1 line | product FE | seg_T10={g}"]["beta"].iloc[0]
        assert got == pytest.approx(b, abs=5e-4), g

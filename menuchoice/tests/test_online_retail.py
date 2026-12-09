"""Phase 1 gate for Online Retail II, plus a regression test against the original paper.

The reference numbers come from the original study's out/cleaning_waterfall.csv and
out/elasticity_models_v2.csv / diagnostics_v2.csv. If one of these tests fails, the new
pipeline no longer reproduces the paper, and that must be explained before going further.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice.adapters import online_retail  # noqa: E402
from menuchoice.reduced_form import headline  # noqa: E402
from menuchoice.schema import SchemaError, validate  # noqa: E402
from menuchoice.versions import build_versions  # noqa: E402

RAW = ROOT / "data" / "raw" / "online_retail_II_raw.parquet"


@pytest.fixture(scope="module")
def pipeline():
    raw = online_retail.load_raw(RAW)
    cleaned, waterfall = online_retail.clean(raw)
    std = online_retail.to_standard(cleaned)
    return raw, waterfall, std, build_versions(std)


@pytest.fixture(scope="module")
def a0_headline(pipeline):
    return {r["metric"]: r["value"] for r in headline(pipeline[3]["A0"])}


def test_waterfall_reconciles_to_raw(pipeline):
    raw, wf, std, _ = pipeline
    assert wf["rows_after"].iloc[0] == len(raw)
    assert len(raw) - wf["rows_dropped"].sum() == len(std)


def test_waterfall_matches_original_paper(pipeline):
    wf = pipeline[1].set_index("step")
    assert wf.loc["raw", "rows_after"] == 1_067_371
    assert wf.loc["cancellation invoices (prefix C)", "rows_dropped"] == 19_494
    assert wf.loc["non-standard stock codes", "rows_after"] == 1_036_877
    assert pipeline[2]["is_dup"].sum() == 33_663


def test_a0_reproduces_original_sample(pipeline):
    a0 = pipeline[3]["A0"]
    assert len(a0) == 968_323
    assert a0["product_id"].nunique() == 3_000


def test_a0_reproduces_original_slopes(a0_headline):
    assert a0_headline["L1 slope (product FE)"] == pytest.approx(-1.4798, abs=5e-4)
    assert a0_headline["L2 slope (product x month FE)"] == pytest.approx(-1.6426, abs=5e-4)
    assert a0_headline["D2 contribution schedule"] == pytest.approx(-1.5463, abs=5e-4)
    assert a0_headline["D2 schedule share of L2 slope"] == pytest.approx(0.9414, abs=5e-4)


def test_eq3_is_an_exact_identity(a0_headline):
    total = a0_headline["D2 contribution schedule"] + a0_headline["D2 contribution residual"]
    assert total == pytest.approx(a0_headline["L2 slope (product x month FE)"], abs=1e-8)


def test_aggregation_preserves_units_and_spend(pipeline):
    std, v = pipeline[2], pipeline[3]
    a0_like = std[~std["is_dup"] & std["product_id"].isin(set(v["A0"]["product_id"]))]
    assert v["A1"]["quantity"].sum() == pytest.approx(a0_like["quantity"].sum())
    assert v["A1"]["spend"].sum() == pytest.approx(a0_like["spend"].sum())
    assert not v["A1"].duplicated(["invoice_id", "product_id"]).any()
    assert len(v["A2"]) == len(v["A1"])  # same groups; A2 only adds units inside them


def test_schema_rejects_bad_lines(pipeline):
    bad = pipeline[2].head(5).copy()
    bad.loc[bad.index[0], "quantity"] = 0
    with pytest.raises(SchemaError):
        validate(bad)

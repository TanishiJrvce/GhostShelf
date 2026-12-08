"""Fast checks on the pilot's building blocks, on 60 real products from Year1."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import pilot  # noqa: E402  (first: it loads pyarrow before torch)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from menuchoice.choice import ChoiceModel, build_cells  # noqa: E402
from menuchoice.counterfactual import flatten  # noqa: E402
from menuchoice.menu import fit_step_menu, pava_nonincreasing  # noqa: E402


@pytest.fixture(scope="module")
def small():
    a1 = pilot.load_a1(ROOT / "data" / "raw" / "online_retail_II_raw.parquet")
    y1 = a1[a1["date"] < pilot.SPLIT_DATE]
    keep = y1["product_id"].value_counts().index[:60]
    lines = y1[y1["product_id"].isin(keep)].copy()
    grid = pilot.make_grid(lines)
    menu = fit_step_menu(lines)
    data = build_cells(lines, menu, grid)
    return lines, grid, menu, data


def test_pava_is_nonincreasing_and_keeps_weighted_mean():
    y, w = np.array([0.0, 0.1, -0.2, -0.1, -0.5]), np.array([1, 2, 1, 3, 1.0])
    z = pava_nonincreasing(y, w)
    assert np.all(np.diff(z) <= 1e-12)
    assert np.isclose((z * w).sum(), (y * w).sum())


def test_menu_steps_never_rise(small):
    d = small[2].delta.to_numpy()
    assert np.allclose(d[:, 0], 0)
    assert np.all(np.diff(d, axis=1) <= 1e-9)


def test_probabilities_sum_to_one(small):
    m = ChoiceModel(small[3], within=True)
    m.fit_theta(0.02)
    P = m.probabilities(0.02)
    assert torch.allclose(P.sum(1), torch.ones(P.shape[0], dtype=P.dtype, device=P.device), atol=1e-9)


def test_flattening_with_zero_sensitivity_changes_nothing(small):
    data = small[3]
    m = ChoiceModel(data, within=True)
    m.fit_theta(0.0)
    f = flatten(m, 0.0, pilot.rare_options(data, m))
    assert abs(f["change E[log q]"]) < 1e-9 and abs(f["change E[q] %"]) < 1e-7


def test_fit_reaches_the_same_optimum_from_different_starts(small):
    data = small[3]
    m1 = ChoiceModel(data, within=True)
    ll1 = m1.fit_theta(0.02)
    m2 = ChoiceModel(data, within=True)
    m2.fit_theta(0.1)
    ll2 = m2.fit_theta(0.02)
    assert ll1 == pytest.approx(ll2, abs=1e-3 * abs(ll1) / 1e4)

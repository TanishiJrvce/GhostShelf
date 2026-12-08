"""The pilot, end to end: Online Retail II, data version A1, frozen six-tier step menu, one a,
whole-quantity choice likelihood, menu flattening.

Each function here is one step a script or test can call on its own.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .adapters import online_retail
from .categories import product_categories
from .choice import ChoiceModel, OptionGrid, build_cells
from .counterfactual import flatten
from .menu import cell_key, fit_step_menu
from .simulate import simulate_lines
from .versions import build_versions

SPLIT_DATE = pd.Timestamp("2010-12-01")      # the original study's Year1 / Year2 split
A_GRID = [0.0, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12]
Q_MAX_PCT, Q_TOP_PCT = 0.995, 0.9999         # option cap and tail end, from training quantities
RARE_MIN_COUNT = 5                            # an option seen fewer times than this is "rare"


def load_a1(raw_path: Path) -> pd.DataFrame:
    raw = online_retail.load_raw(raw_path)
    cleaned, _ = online_retail.clean(raw)
    std = online_retail.to_standard(cleaned)
    a1 = build_versions(std)["A1"]
    cats = product_categories(std[std["product_id"].isin(a1["product_id"].unique())])
    a1["category"] = a1["product_id"].map(cats)
    a1["cell"] = cell_key(a1)
    return a1


def make_grid(train: pd.DataFrame) -> OptionGrid:
    q = train["quantity"]
    return OptionGrid.build(int(np.ceil(q.quantile(Q_MAX_PCT))), float(np.ceil(q.quantile(Q_TOP_PCT))))


def fit_pilot(lines: pd.DataFrame, grid: OptionGrid, a_grid=A_GRID):
    """Stage 1 then Stage 2 on `lines`. Returns (menu, data, model, estimate)."""
    menu = fit_step_menu(lines)
    data = build_cells(lines, menu, grid)
    model = ChoiceModel(data, within=True)
    model.fit_theta(float(np.median(a_grid)))  # warm start
    est = model.estimate(a_grid)
    est["interval_uncalibrated"] = model.profile_interval(est)
    return menu, data, model, est


def rare_options(data, model) -> np.ndarray:
    counts = data.counts.sum(0)
    g = data.grid
    per_q = np.where(g.is_tail, 0.0, counts[np.minimum(np.round(g.q).astype(int) - 1, g.q_max)])
    return g.is_tail | (per_q < RARE_MIN_COUNT)


def placebo(data, menu, seeds=(0, 1, 2), a_grid=A_GRID):
    """Permute each product x price list's monthly price levels; a should collapse towards 0."""
    from .choice import reprice
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        perm = data.cells.groupby(["product_id", "price_list"])["a_c"].transform(
            lambda x: rng.permutation(x.to_numpy()))
        m = ChoiceModel(reprice(data, menu, a_c=perm), within=True)
        m.fit_theta(float(np.median(a_grid)))
        e = m.estimate(a_grid)
        out.append(dict(seed=s, a_hat=e["a_hat"], ll_gain=e["ll_hat"] - e["ll"][0]))
    return pd.DataFrame(out)


def recovery(model, grid, a_true, reps=3, seed=0, a_grid=A_GRID):
    """Simulate from the fitted model at a_true, re-run BOTH stages, re-estimate a."""
    model.fit_theta(a_true)
    out = []
    for r in range(reps):
        rng = np.random.default_rng(seed + r)
        sim = simulate_lines(model, a_true, rng)
        _, _, _, e = fit_pilot(sim, grid, a_grid)
        lo, hi = e["interval_uncalibrated"]
        out.append(dict(a_true=a_true, rep=r, a_hat=e["a_hat"], lo=lo, hi=hi,
                        covered=bool(lo <= a_true <= hi)))
    return pd.DataFrame(out)


def transfer_params(src: ChoiceModel, dst: ChoiceModel):
    """Copy fitted parameters to a model built on new cells (groups and units matched by name)."""
    p = {}
    gmap = [src.data.groups.index(g) if g in src.data.groups else -1 for g in dst.data.groups]
    phi = src.params["phi"]
    p["phi"] = torch.stack([phi[i] if i >= 0 else torch.zeros_like(phi[0]) for i in gmap])
    for k in ("slope", "lin"):
        if k in src.params:
            pos = pd.Series(np.arange(len(src.units)), index=src.units)
            idx = pos.reindex(dst.units).to_numpy()
            v = torch.zeros(len(dst.units), dtype=phi.dtype, device=phi.device)
            ok = ~np.isnan(idx)
            v[torch.tensor(np.where(ok)[0], device=phi.device)] = src.params[k][torch.tensor(idx[ok].astype(int), device=phi.device)]
            p[k] = v
    if "a_between" in src.params:
        p["a_between"] = src.params["a_between"].clone()
    dst.params = p


def holdout(a1: pd.DataFrame, grid: OptionGrid, a_grid=A_GRID, split_date=SPLIT_DATE):
    """Train before split_date, score the choices from split_date on (log-likelihood per choice) against
    two baselines. The default is the original study's Year1 / Year2 split of Online Retail II."""
    train, test = a1[a1["date"] < split_date], a1[a1["date"] >= split_date]
    menu, data, model, est = fit_pilot(train, grid, a_grid)
    test = test[test["product_id"].isin(menu.pbar.index)]
    tdata = build_cells(test, menu, grid, groups=data.groups)
    rows = []
    for name, a in [("MenuChoice pilot (a_hat)", est["a_hat"]), ("same model, a = 0", 0.0)]:
        model.fit_theta(a)
        tm = ChoiceModel(tdata, within=True)
        transfer_params(model, tm)
        rows.append(dict(model=name, a=a, ll_per_choice=float(tm.loglik(tm.params, a)) / tm.N))
    # empirical option frequencies per group from training (add-one smoothing)
    freq = pd.DataFrame(data.counts).groupby(data.cells["group"].to_numpy()).sum() + 1
    logp = np.log(freq.div(freq.sum(1), axis=0))
    lp = logp.reindex(tdata.cells["group"]).to_numpy()
    rows.append(dict(model="empirical frequencies by group", a=np.nan,
                     ll_per_choice=float((tdata.counts * lp).sum() / tdata.counts.sum())))
    return pd.DataFrame(rows), est, len(test)


def bootstrap(a1: pd.DataFrame, grid: OptionGrid, draws=10, seed=0, a_grid=A_GRID):
    """Product-cluster bootstrap that re-runs BOTH stages on every draw."""
    rng = np.random.default_rng(seed)
    prods = a1["product_id"].unique()
    by_prod = dict(tuple(a1.groupby("product_id")))
    out = []
    for b in range(draws):
        pick = rng.choice(prods, size=len(prods), replace=True)
        parts = []
        for i, p in enumerate(pick):
            x = by_prod[p].copy()
            x["product_id"] = f"{p}#{i}"
            parts.append(x)
        lines = pd.concat(parts, ignore_index=True)
        lines["cell"] = cell_key(lines)
        menu, data, model, est = fit_pilot(lines, grid, a_grid)
        f = flatten(model, est["a_hat"], rare_options(data, model))
        out.append(dict(draw=b, a_hat=est["a_hat"], **f))
    return pd.DataFrame(out)

"""Full MenuChoice on Online Retail II (version A1).

    python scripts/menuchoice_full.py ablation   # menu network on Year1 + learned price lists; score Year2: baseline -> full model
    python scripts/menuchoice_full.py final      # full model on all data: alpha by buyer type, menu flattening

Outputs go to results/full_<stage>.csv.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from menuchoice import pilot  # noqa: E402  (loads pyarrow before torch)
from menuchoice import choice_net as cn  # noqa: E402
from menuchoice import gpu  # noqa: E402
from menuchoice.menu import fit_step_menu, tier_of  # noqa: E402
from menuchoice.menu_net import fit_menu  # noqa: E402

import torch  # noqa: E402

OUT = Path(__import__("os").environ.get("MENUCHOICE_OUT", str(ROOT / "results")))  # dry runs write elsewhere
OUT.mkdir(parents=True, exist_ok=True)
stage = sys.argv[1]
gpu.setup()
t0 = time.time()
a1 = pilot.load_a1(ROOT / "data" / "raw" / "online_retail_II_raw.parquet")
a1 = a1.sort_values("date").reset_index(drop=True)
SMOKE = __import__("os").environ.get("MENUCHOICE_SMOKE") == "1"   # quick dry run on 200 products
EPOCHS = int(__import__("os").environ.get("MENUCHOICE_EPOCHS", "1" if SMOKE else "8"))
if SMOKE:
    a1 = a1[a1["product_id"].isin(a1["product_id"].value_counts().index[:200])].reset_index(drop=True)
train_mask = (a1["date"] < pilot.SPLIT_DATE).to_numpy()
grid = pilot.make_grid(a1[train_mask])
groups = sorted((a1["category"] + " | " + a1["price_list"]).unique())
print(f"A1 purchases {len(a1):,} (Year1 {train_mask.sum():,}); options 1..{grid.q_max} + tail to {grid.q_top:.0f}", flush=True)


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


def cell_frame(lines, levels):
    first = lines.groupby("cell", sort=False)[["product_id", "category", "price_list"]].first()
    return first.join(levels.rename("a_c")).reset_index()


def build_costs(lines_fit, menu_kind):
    """Fit a menu on lines_fit, then price every cell of A1. Returns cells, abs price (cells x O), pbar."""
    if menu_kind == "learned":
        lm, table = fit_menu(lines_fit, steps=200 if SMOKE else 3000, verbose=False)
        levels = lm.cell_levels(a1)
        cells = cell_frame(a1, levels)
        logp = lm.log_price_grid(cells, grid.q)
        pbar, extra = lm.pbar, (lm, table)
    else:
        sm = fit_step_menu(lines_fit)
        levels = sm.cell_levels(a1)
        cells = cell_frame(a1, levels)
        delta = sm.delta_for(cells["product_id"].to_numpy(), cells["category"].to_numpy())
        logp = cells["a_c"].to_numpy()[:, None] + delta[:, tier_of(grid.q)]
        pbar, extra = sm.pbar, (sm, None)
    pb = pbar.reindex(cells["product_id"]).to_numpy()
    ok = np.isfinite(logp).all(1) & np.isfinite(pb)
    return cells, np.exp(logp), pb, ok, extra


def tensors(cells, abs_price, pb, ok, lines_w):
    """cost per cell and the purchase-weighted average cost per unit (product x price list)."""
    rel = abs_price / pb[:, None]
    rel[~ok] = 1.0
    cost = torch.tensor(rel * grid.q, dtype=cn.T32, device=cn.DEVICE)
    unit_of_cell = (cells["product_id"] + "|" + cells["price_list"])
    ucodes, units = pd.factorize(unit_of_cell)
    # Same definition as the exact solver: purchase-weighted average over the unit's complete-menu cells
    # in the fitting data. Units with no fitting purchases (seen only later) fall back to equal weights.
    w = lines_w.groupby("cell").size().reindex(cells["cell"]).fillna(0).to_numpy() * ok
    unit_has = np.bincount(ucodes, weights=w, minlength=len(units)) > 0
    w = np.where(unit_has[ucodes], w, ok.astype(float))
    num = np.zeros((len(units), len(grid.q))); den = np.zeros(len(units))
    np.add.at(num, ucodes, w[:, None] * rel * grid.q); np.add.at(den, ucodes, w)
    # A unit with no complete-menu cell at all has no usable purchase (keep_mask drops them all), so its
    # average cost is never read; it is set to 0 explicitly rather than left as 0/0 = NaN.
    cost_bar = torch.tensor(np.divide(num, den[:, None], out=np.zeros_like(num), where=den[:, None] > 0),
                            dtype=cn.T32, device=cn.DEVICE)
    return cost, cost_bar, ucodes, units


def batchable(lines, cells, ucodes, inv, fm=None, fs=None):
    cpos = pd.Series(np.arange(len(cells)), index=cells["cell"])
    ci = cpos.reindex(lines["cell"]).to_numpy()
    ui = ucodes[ci]
    return cn.make_batchable(lines, grid, ci, ui, groups, inv, fm, fs)


from menuchoice.choice import ChoiceModel, cell_data_from_prices  # noqa: E402
EXACT_GRID = [0.0, 0.02, 0.03, 0.04, 0.06]


def exact_fit(lines_fit, cells, absp, pb, ok):
    """The model without buyer types, estimated exactly (block-Newton, within design), alpha profiled."""
    cd = cell_data_from_prices(lines_fit, cells, absp, pb, ok, grid)
    cm = ChoiceModel(cd, within=True)
    cm.fit_theta(0.03)
    est = cm.estimate(EXACT_GRID)
    log(f"exact fit: alpha {est['a_hat']:.4f}; profile ll - max: "
        + ", ".join(f"{a:g}: {l - est['ll_hat']:.1f}" for a, l in zip(est['grid'], est['ll'])))
    gpu.release()
    return cm, est


def option_logfreq(lines):
    """log of the empirical option frequencies per group (add-one smoothing): the baseline model."""
    oi = grid.option_index(lines["quantity"].to_numpy())
    gi = (lines["category"] + " | " + lines["price_list"]).map({g: i for i, g in enumerate(groups)}).to_numpy()
    cnt = np.ones((len(groups), grid.n_options)); np.add.at(cnt, (gi, oi), 1)
    return np.log(cnt / cnt.sum(1, keepdims=True))




def keep_mask(cells, ok, lines):
    """True for lines whose cell has a complete menu (price known at every option)."""
    pos = pd.Series(np.arange(len(cells)), index=cells["cell"]).reindex(lines["cell"]).to_numpy()
    out = np.zeros(len(lines), bool)
    found = ~np.isnan(pos)
    out[found] = ok[pos[found].astype(int)]
    return out


def segment_labels(inv, lines):
    """The original study's T = 10 segments for every line, from the buyer's strictly earlier invoices."""
    iv = inv.copy()
    g = iv.groupby("buyer_id")
    iv["prior_lines"] = g["lines_raw"].cumsum() - iv["lines_raw"]
    iv["prior_units"] = g["units"].cumsum() - iv["units"]
    seg = np.where(iv["pos"] < 2, "New",
                   np.where(iv["prior_units"] / iv["prior_lines"].clip(lower=1) >= 10, "Wholesale-like", "Retail-like"))
    label = pd.Series(seg, index=iv["invoice_id"]).reindex(lines["invoice_id"]).fillna("Guest").to_numpy()
    label[lines["buyer_id"].isna().to_numpy()] = "Guest"
    return label


def save_menu_tables(lm, table, tag, lines=None):
    pd.set_option("display.width", 200)
    bt = lm.breakpoints_table(lines=lines)
    bt.to_csv(OUT / f"full_menu_breakpoints_{tag}.csv", index=False)
    table.to_csv(OUT / f"full_menu_types_{tag}.csv", index=False)
    log("menu types, held-out negative log-likelihood per line (lower is better):\n" + table.to_string(index=False))
    log("learned active price steps (median product):\n" + bt[bt["active"]].round(2).to_string(index=False))


if stage == "ablation":
    train_all, test_all = a1[train_mask], a1[~train_mask]
    inv = cn.invoice_table(a1)
    # validation: 10% of Year1 invoices, used only to pick the best training epoch
    rng = np.random.default_rng(0)
    tr_inv = train_all["invoice_id"].unique()
    val_inv = set(rng.choice(tr_inv, size=len(tr_inv) // 10, replace=False))
    is_val = train_all["invoice_id"].isin(val_inv).to_numpy()
    menus = {}
    for kind in ("step", "learned"):
        cells, absp, pb, ok, extra = build_costs(train_all[~is_val], kind)
        menus[kind] = (cells, ok, absp, pb) + tensors(cells, absp, pb, ok, train_all[~is_val])
        if kind == "learned":
            save_menu_tables(extra[0], extra[1], "year1", train_all[~is_val])
    # ONE common set of Year2 purchases, scored by every model (fair comparison)
    common_te = np.ones(len(test_all), bool)
    for kind, (cells, ok, *_rest) in menus.items():  # noqa: B007
        common_te &= keep_mask(cells, ok, test_all)
    test = test_all[common_te]
    log(f"Year2 purchases scored by every model: {len(test):,} of {len(test_all):,}")
    inv_tr = inv[inv["date"] < pilot.SPLIT_DATE]
    fm = inv_tr[cn.INV_FEATURES].to_numpy(float).mean(0); fs = inv_tr[cn.INV_FEATURES].to_numpy(float).std(0) + 1e-6
    rows = []
    ph = option_logfreq(train_all[~is_val])
    base = ph
    oi = grid.option_index(test["quantity"].to_numpy())
    gi = (test["category"] + " | " + test["price_list"]).map({g: i for i, g in enumerate(groups)}).to_numpy()
    rows.append(dict(model="baseline: empirical quantity frequencies by group", ll_per_purchase=float(base[gi, oi].mean()),
                     year2_purchases=len(test)))
    log(rows[-1])
    specs = [("pilot structure: fixed tiers, one alpha", "step", False, False),
             ("+ menu network (learned breaks)", "learned", False, False),
             ("+ buyer-type encoder", "learned", True, False),
             ("full MenuChoice: alpha per buyer type", "learned", True, True)]
    exact = {}
    for name, kind, use_buyer, het in specs:
        cells, ok, absp, pb, cost, cost_bar, ucodes, units = menus[kind]
        fit_lines = train_all[~is_val & keep_mask(cells, ok, train_all)]
        if kind not in exact:   # the model without buyer types, estimated exactly on the same fit lines
            log(f"exact estimation, {kind} menu")
            exact[kind] = exact_fit(fit_lines, cells, absp, pb, ok)
        val_lines = train_all[is_val & keep_mask(cells, ok, train_all)]
        dtr, _, _ = batchable(fit_lines, cells, ucodes, inv, fm, fs)
        dva, _, _ = batchable(val_lines, cells, ucodes, inv, fm, fs)
        dte, _, _ = batchable(test, cells, ucodes, inv, fm, fs)
        torch.manual_seed(0)
        model = cn.ChoiceNet(grid, cost, cost_bar, len(units), len(groups), ph, use_buyer=use_buyer, het_alpha=het)
        cm, est = exact[kind]
        cn.init_from_exact(model, cm, est["a_hat"], groups, units)
        if use_buyer:            # learn the buyer-type layer on top of the exact estimates
            log(f"training: {name}")
            cn.train(model, dtr, epochs=EPOCHS, val=dva)
        ll, alphas = cn.evaluate(model, dte)
        rows.append(dict(model=name, ll_per_purchase=ll, mean_alpha=float(alphas.mean()),
                         alpha_p10=float(np.quantile(alphas, 0.1)), alpha_p90=float(np.quantile(alphas, 0.9)),
                         year2_purchases=int(dte.n)))
        log(rows[-1])
        pd.DataFrame(rows).to_csv(OUT / "full_ablation.csv", index=False)   # saved after every model
    res = pd.DataFrame(rows)
    log("Year-2 log-likelihood per purchase (higher is better):\n" + res.round(4).to_string(index=False))

elif stage == "final":
    inv = cn.invoice_table(a1)
    rng = np.random.default_rng(0)
    all_inv = a1["invoice_id"].unique()
    val_inv = set(rng.choice(all_inv, size=len(all_inv) // 10, replace=False))
    cells, absp, pb, ok, extra = build_costs(a1, "learned")
    save_menu_tables(extra[0], extra[1], "all", a1)
    cells.to_parquet(OUT / "full_menu_cells.parquet", index=False)
    np.savez_compressed(OUT / "full_menu_prices.npz", absp=absp, pb=pb, ok=ok)
    lines = a1[keep_mask(cells, ok, a1)].reset_index(drop=True)
    cost, cost_bar, ucodes, units = tensors(cells, absp, pb, ok, lines[~lines["invoice_id"].isin(val_inv).to_numpy()])
    lines = a1[keep_mask(cells, ok, a1)].reset_index(drop=True)
    is_val = lines["invoice_id"].isin(val_inv).to_numpy()
    data, fm, fs = batchable(lines, cells, ucodes, inv)
    dfit, _, _ = batchable(lines[~is_val], cells, ucodes, inv, fm, fs)
    dva, _, _ = batchable(lines[is_val], cells, ucodes, inv, fm, fs)
    torch.manual_seed(0)
    model = cn.ChoiceNet(grid, cost, cost_bar, len(units), len(groups), option_logfreq(lines[~is_val]),
                         use_buyer=True, het_alpha=True)
    log("exact estimation of the model without buyer types (all data, minus validation invoices)")
    cm, est = exact_fit(lines[~is_val], cells, absp, pb, ok)
    cn.init_from_exact(model, cm, est["a_hat"], groups, units)
    cn.train(model, dfit, epochs=EPOCHS, val=dva)
    torch.save(model.state_dict(), OUT / "full_model.pt")
    ll, alphas = cn.evaluate(model, data)
    log(f"full-data fit: log-likelihood per purchase {ll:.4f}; mean alpha {alphas.mean():.4f}")
    label = segment_labels(inv, lines)
    abs_t = torch.tensor(absp, dtype=cn.T32, device=cn.DEVICE)
    rows = []
    for name in ["all", "Guest", "New", "Retail-like", "Wholesale-like"]:
        m = np.ones(len(lines), bool) if name == "all" else label == name
        if not m.any():
            continue
        sub = torch.tensor(np.where(m)[0], device=cn.DEVICE)
        f = cn.flatten(model, data, abs_t, subset=sub)
        rows.append(dict(segment=name, mean_alpha=float(alphas[m].mean()), alpha_p10=float(np.quantile(alphas[m], 0.1)),
                         alpha_p90=float(np.quantile(alphas[m], 0.9)), **f))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "full_final.csv", index=False)
    pd.set_option("display.width", 220)
    log("price sensitivity and menu flattening by the original study's buyer segments:\n"
        + res.round(4).to_string(index=False))
elif stage == "showcase":
    # Known-answer test (Design C): plant the fitted full model as the truth, simulate every purchase's
    # quantity from it, rebuild buyer histories from the SIMULATED purchases, re-estimate everything
    # (exact fixed effects, then the buyer layer) and compare what is recovered with what was planted.
    # The menu is held at its fitted values: this tests Stage 2, the part whose identification is new.
    inv = cn.invoice_table(a1)
    rng = np.random.default_rng(0)
    all_inv = a1["invoice_id"].unique()
    val_inv = set(rng.choice(all_inv, size=len(all_inv) // 10, replace=False))
    cells = pd.read_parquet(OUT / "full_menu_cells.parquet")           # the final stage's exact menu
    z = np.load(OUT / "full_menu_prices.npz")
    absp, pb, ok = z["absp"], z["pb"], z["ok"]
    lines = a1[keep_mask(cells, ok, a1)].reset_index(drop=True)
    fit_w = lines[~lines["invoice_id"].isin(val_inv).to_numpy()]
    cost, cost_bar, ucodes, units = tensors(cells, absp, pb, ok, fit_w)
    data, fm, fs = batchable(lines, cells, ucodes, inv)
    truth = cn.ChoiceNet(grid, cost, cost_bar, len(units), len(groups), option_logfreq(fit_w), use_buyer=True, het_alpha=True)
    truth.load_state_dict(torch.load(OUT / "full_model.pt", map_location=cn.DEVICE))
    _, alpha_true = cn.evaluate(truth, data)
    sim = lines.copy()
    sim["quantity"] = cn.simulate_quantities(truth, data, grid, seed=1)
    cpos = pd.Series(np.arange(len(cells)), index=cells["cell"]).reindex(sim["cell"]).to_numpy().astype(int)
    qi = np.clip(np.round(sim["quantity"].to_numpy()), 1, grid.q_top).astype(int)
    # price column: the quantity itself up to q_max; in the tail, the nearest tail node (in log q)
    tail_cols = np.where(grid.is_tail)[0]
    nearest = tail_cols[np.abs(np.log(grid.q[tail_cols])[None, :] - np.log(np.maximum(qi, 1))[:, None]).argmin(1)]
    qcol = np.where(qi <= grid.q_max, qi - 1, nearest)
    sim["unit_price"] = absp[cpos, qcol]
    sim["spend"] = sim["quantity"] * sim["unit_price"]
    # Fixed-design simulation: buyers' histories (the covariates the encoder reads) are the REAL ones,
    # exactly as in the planted truth; only the current purchase quantities are redrawn. Rebuilding the
    # histories from simulated quantities would make the planted alpha depend on information the
    # estimator never sees, so part of the truth would be unrecoverable by construction.
    is_val = sim["invoice_id"].isin(val_inv).to_numpy()
    dsim, fm2, fs2 = batchable(sim, cells, ucodes, inv, fm, fs)
    dfit, _, _ = batchable(sim[~is_val], cells, ucodes, inv, fm, fs)
    dva, _, _ = batchable(sim[is_val], cells, ucodes, inv, fm, fs)
    torch.manual_seed(1)
    est_model = cn.ChoiceNet(grid, cost, cost_bar, len(units), len(groups), option_logfreq(sim[~is_val]),
                             use_buyer=True, het_alpha=True)
    log("showcase: exact estimation on simulated purchases")
    cm, est = exact_fit(sim[~is_val], cells, absp, pb, ok)
    cn.init_from_exact(est_model, cm, est["a_hat"], groups, units)
    cn.train(est_model, dfit, epochs=EPOCHS, val=dva)
    _, alpha_hat = cn.evaluate(est_model, dsim)
    label = segment_labels(inv, lines)
    abs_t = torch.tensor(absp, dtype=cn.T32, device=cn.DEVICE)
    rows = []
    for name in ["all", "Guest", "New", "Retail-like", "Wholesale-like"]:
        m = np.ones(len(lines), bool) if name == "all" else label == name
        if not m.any():
            continue
        sub = torch.tensor(np.where(m)[0], device=cn.DEVICE)
        ft = cn.flatten(truth, data, abs_t, subset=sub)
        fe = cn.flatten(est_model, dsim, abs_t, subset=sub)
        rows.append(dict(segment=name, alpha_true=float(alpha_true[m].mean()), alpha_recovered=float(alpha_hat[m].mean()),
                         alpha_corr_within_segment=float(np.corrcoef(alpha_true[m], alpha_hat[m])[0, 1]) if m.sum() > 2 else np.nan,
                         flattening_true_pct=ft["change E[q] %"], flattening_recovered_pct=fe["change E[q] %"]))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "full_showcase.csv", index=False)
    pd.set_option("display.width", 220)
    log("known-answer showcase (planted vs recovered):\n" + res.round(4).to_string(index=False))
elif stage == "economics":
    # The economics layer on the final fitted model and its exact menu (no refitting).
    from menuchoice import economics as ec
    inv = cn.invoice_table(a1)
    rng = np.random.default_rng(0)
    all_inv = a1["invoice_id"].unique()
    val_inv = set(rng.choice(all_inv, size=len(all_inv) // 10, replace=False))
    cells = pd.read_parquet(OUT / "full_menu_cells.parquet")
    z = np.load(OUT / "full_menu_prices.npz")
    absp, pb, ok = z["absp"], z["pb"], z["ok"]
    lines = a1[keep_mask(cells, ok, a1)].reset_index(drop=True)
    fit_w = lines[~lines["invoice_id"].isin(val_inv).to_numpy()]
    cost, cost_bar, ucodes, units = tensors(cells, absp, pb, ok, fit_w)
    data, fm, fs = batchable(lines, cells, ucodes, inv)
    model = cn.ChoiceNet(grid, cost, cost_bar, len(units), len(groups), option_logfreq(fit_w), use_buyer=True, het_alpha=True)
    model.load_state_dict(torch.load(OUT / "full_model.pt", map_location=cn.DEVICE))
    label = segment_labels(inv, lines)
    abs_t = torch.tensor(absp, dtype=cn.T32, device=cn.DEVICE)
    ew = ec.elasticity_and_welfare(model, data, abs_t, pb, label)
    ew.to_csv(OUT / "economics_elasticity_welfare.csv", index=False)
    pd.set_option("display.width", 220)
    log("price elasticity, consumer surplus and revenue from quantity discounts, by segment:\n"
        + ew.round(4).to_string(index=False))
    bt = pd.read_csv(OUT / "full_menu_breakpoints_all.csv")
    bu = ec.bunching(lines, bt)
    bu.to_csv(OUT / "economics_bunching.csv", index=False)
    log("bunching at the learned price breaks:\n"
        + (bu.round(3).to_string(index=False) if len(bu) else "no active breaks"))
    dc = ec.dominated_choices(model, data, abs_t, grid)
    pd.DataFrame([dc]).to_csv(OUT / "economics_dominated.csv", index=False)
    log(f"dominated quantities (all-unit menu): {dc}")
else:
    raise SystemExit(f"unknown stage {stage!r}: use ablation, final, showcase or economics")

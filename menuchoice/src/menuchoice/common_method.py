"""The original study's methodology as ONE protocol that runs on any dataset (Design A's common method).

Ported from the original scripts (10_segments_and_panel.py, 11_elasticity_models.py,
12_predictive_comparison.py, 13_diagnostics.py) and kept faithful to them, so Online Retail II version A0
reproduces the paper. Everything is an ASSOCIATION under the seller's price schedule, as in the paper.

Steps (the brief's list):
  1-3  cleaning, product-level lines, validation          -> adapters + schema (upstream)
  4    quantity tiers: common (1/2-5/6-11/12-23/24-99/100+) and dataset-adaptive (sensitivity)
  5    fixed-effects slopes L1, L2 (+ L2b with the price list held fixed)
  6    between- vs within-tier decomposition D2 (+ D2b)
  7    multiple price definitions: weekly panel, W1-W7
  8    small-quantity robustness S1
  9    historical buyer segments T = 6, 10, 20 (strictly earlier invoices)
  10   category and time heterogeneity with Wald tests of equal slopes
  11   leak-free out-of-time prediction comparison B0, B1, G0, G1, G2
and Design B's methodological ablations A0-A6, assembled from the above.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from .reduced_form import TIER_BINS, TIER_LABELS, add_features, demean_fe, headline, tier_decomposition

SEGMENT_THRESHOLDS = {"seg_T6": 6, "seg_T10": 10, "seg_T20": 20}   # mean units per line in earlier invoices
MIN_PRIOR_INVOICES = 2
SMALL_LINE_MAX = 5


# ----------------------------------------------------------------------------- estimation helpers
def fe_fit(df, y, xs, fe_cols, cluster="product_id"):
    d = demean_fe(df, [y] + xs, fe_cols)
    groups = pd.factorize(df[cluster])[0]
    return sm.OLS(d[y], d[xs]).fit(cov_type="cluster", cov_kwds={"groups": groups}), d


def slope_row(spec, df, y, x, fe_cols, **extra):
    fit, d = fe_fit(df, y, [x], fe_cols)
    b, se = float(fit.params[x]), float(fit.bse[x])
    return dict(spec=spec, beta=b, se_cluster=se, ci_lo=b - 1.96 * se, ci_hi=b + 1.96 * se, n=int(fit.nobs),
                n_clusters=int(df["product_id"].nunique()), **extra)


# ----------------------------------------------------------------------------- step 9: segments
def buyer_segments(lines: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Segment of every line's invoice from the buyer's STRICTLY EARLIER invoices (all products)."""
    h = history[history["buyer_id"].notna()]
    inv = (h.groupby(["buyer_id", "invoice_id"])
           .agg(inv_date=("date", "min"), n_lines=("quantity", "size"), units=("quantity", "sum"))
           .reset_index().sort_values(["buyer_id", "inv_date", "invoice_id"]))
    g = inv.groupby("buyer_id")
    inv["n_prior_invoices"] = g.cumcount()
    prior_lines = g["n_lines"].cumsum() - inv["n_lines"]
    prior_units = g["units"].cumsum() - inv["units"]
    mean_q = prior_units / prior_lines.where(prior_lines > 0)
    ok = inv["n_prior_invoices"] >= MIN_PRIOR_INVOICES
    for name, thr in SEGMENT_THRESHOLDS.items():
        seg = np.full(len(inv), "New/Unclassified", dtype=object)
        seg[(ok & (mean_q >= thr)).to_numpy()] = "Wholesale-like"
        seg[(ok & (mean_q < thr)).to_numpy()] = "Retail-like"
        inv[name] = seg
    out = lines.merge(inv[["invoice_id", "n_prior_invoices"] + list(SEGMENT_THRESHOLDS)], on="invoice_id", how="left")
    for name in SEGMENT_THRESHOLDS:
        out[name] = out[name].fillna("Guest")
    out["n_prior_invoices"] = out["n_prior_invoices"].fillna(0)
    return out


# ----------------------------------------------------------------------------- step 7: price definitions
def weekly_panel(lines: pd.DataFrame) -> pd.DataFrame:
    d = lines.copy()
    d["week"] = pd.to_datetime(d["date"]).dt.to_period("W").dt.start_time
    cnt = (d.groupby(["product_id", "week", "unit_price"]).size().rename("mode_n").reset_index()
           .sort_values(["product_id", "week", "mode_n", "unit_price"], ascending=[True, True, False, False])
           .drop_duplicates(["product_id", "week"]).rename(columns={"unit_price": "list_price_mode"}))
    agg = (d.groupby(["product_id", "week"])
           .agg(total_qty=("quantity", "sum"), n_lines=("quantity", "size"), revenue=("spend", "sum"),
                list_price_median=("unit_price", "median"), category=("category", "first")).reset_index())
    panel = agg.merge(cnt, on=["product_id", "week"])
    small = d[d["quantity"] <= SMALL_LINE_MAX]
    sc = (small.groupby(["product_id", "week", "unit_price"]).size().rename("n").reset_index()
          .sort_values(["product_id", "week", "n", "unit_price"], ascending=[True, True, False, False]))
    tot = small.groupby(["product_id", "week"]).size().rename("n_small")
    shelf = (sc.drop_duplicates(["product_id", "week"]).rename(columns={"unit_price": "shelf_price"})
             .join(tot, on=["product_id", "week"]))
    panel = panel.merge(shelf[["product_id", "week", "shelf_price", "n_small"]], on=["product_id", "week"], how="left")
    panel.loc[panel["n_small"] < 3, "shelf_price"] = np.nan
    panel["weighted_price"] = panel["revenue"] / panel["total_qty"]
    panel["modal_share"] = panel["mode_n"] / panel["n_lines"]
    panel["ln_q"] = np.log(panel["total_qty"])
    for c, s in [("ln_p_list", "list_price_mode"), ("ln_p_median", "list_price_median"),
                 ("ln_p_weighted", "weighted_price"), ("ln_p_shelf", "shelf_price")]:
        panel[c] = np.log(panel[s])
    panel["week_key"] = panel["week"].astype(str)
    return panel


def price_definitions(panel: pd.DataFrame) -> list:
    sp = [("W1 week | product FE | weighted price", panel, "ln_p_weighted", ["product_id"]),
          ("W2 week | product FE | list price (mode)", panel, "ln_p_list", ["product_id"]),
          ("W3 week | product + week FE | list price (mode)", panel, "ln_p_list", ["product_id", "week_key"]),
          ("W4 week | product + week FE | weighted price", panel, "ln_p_weighted", ["product_id", "week_key"]),
          ("W5 week | product + week FE | list price (median)", panel, "ln_p_median", ["product_id", "week_key"]),
          ("W6 week | product + week FE | shelf price (qty<=5 lines)", panel.dropna(subset=["ln_p_shelf"]),
           "ln_p_shelf", ["product_id", "week_key"]),
          ("W7 week | product + week FE | list mode, >=3 lines, modal share>=0.5",
           panel[(panel["n_lines"] >= 3) & (panel["modal_share"] >= 0.5)], "ln_p_list", ["product_id", "week_key"])]
    rows = []
    for name, df, x, fe in sp:
        if df["product_id"].nunique() >= 5 and len(df) >= 200:
            rows.append(slope_row(name, df, "ln_q", x, fe, family="price definitions"))
    return rows


# ----------------------------------------------------------------------------- step 10: heterogeneity
def heterogeneity(df, y, x, fe_cols, group_col, label):
    """Separate slopes per group, and a joint Wald test that they are equal. Both use only groups large
    enough to estimate a slope (>= 5 products and >= 200 lines): a group of two or three products makes
    the clustered covariance singular and the joint statistic meaningless."""
    out, levels = [], []
    for g in df[group_col].dropna().unique():
        sub = df[df[group_col] == g]
        if sub["product_id"].nunique() < 5 or len(sub) < 200:
            continue
        levels.append(g)
        r = slope_row(f"{label} | {group_col}={g}", sub, y, x, fe_cols, family="heterogeneity", group_col=group_col,
                      group=str(g))
        r["few_clusters"] = r["n_clusters"] < 50
        out.append(r)
    if len(levels) > 1:
        df = df[df[group_col].isin(levels)]
        ref = df[group_col].value_counts().index[0]
        dd, xs = df.copy(), [x]
        for g in levels:
            if g != ref:
                c = f"{x}__x__{g}"
                dd[c] = dd[x] * (dd[group_col] == g).astype(float)
                xs.append(c)
        dd["_pg"] = dd["product_id"].astype(str) + "|" + dd[group_col].astype(str)   # product x group FE
        fit, _ = fe_fit(dd, y, xs, ["_pg" if c == "product_id" else c for c in fe_cols])
        w = fit.wald_test(np.eye(len(xs))[1:], scalar=True)
        out.append(dict(spec=f"{label} | {group_col}: Wald test of equal slopes (ref={ref}, {len(levels)} groups)",
                        family="heterogeneity", group_col=group_col, wald_stat=float(np.squeeze(w.statistic)),
                        p_value=float(w.pvalue), n=int(fit.nobs), groups_tested=len(levels)))
    return out


# ----------------------------------------------------------------------------- step 4b: adaptive tiers
def adaptive_tiers(d: pd.DataFrame, breaks=None) -> list:
    """Dataset-adaptive tiers (Approach 2): sextiles of the quantity distribution, or the menu network's
    learned breaks when given. The decomposition is re-run with them as a sensitivity analysis."""
    q = d["quantity"]
    if breaks is None:
        edges = np.unique(np.quantile(q, np.linspace(0, 1, 7)[1:-1]).round())
        breaks = edges[edges > 1]
        label = "adaptive tiers (quantity sextiles)"
    else:
        label = "adaptive tiers (menu network's learned breaks)"
    bins = np.concatenate([[0], np.asarray(breaks, float) - 0.5, [np.inf]])
    e = d.copy()
    e["tier"] = pd.cut(e["quantity"], bins).astype(str)
    rows = []
    for metric, value, se, n, note in tier_decomposition(e, "prod_month"):
        if not metric.startswith("tier price"):
            rows.append(dict(spec=f"D2 {label}", metric=metric, value=value, se_cluster=se, n=n,
                             breaks=",".join(str(int(b)) for b in breaks)))
    return rows


# ----------------------------------------------------------------------------- step 11: prediction
def prediction_comparison(lines: pd.DataFrame, split_date, seed=42):
    """Leak-free Year1 -> Year2 comparison, as in the original 12_predictive_comparison.py."""
    import lightgbm as lgb
    import statsmodels.formula.api as smf
    d = lines.copy()
    d["Month"] = pd.to_datetime(d["date"]).dt.month
    d["DayOfWeek"] = pd.to_datetime(d["date"]).dt.dayofweek
    d["IsQ4"] = d["Month"].isin([10, 11, 12]).astype(int)
    train, test = d[d["date"] < split_date].copy(), d[d["date"] >= split_date].copy()
    ps = train.groupby("product_id").agg(prod_mean_qty=("ln_q", "mean"), prod_base_price=("ln_p", "mean"),
                                        prod_n_lines=("ln_q", "size"))
    train, test = train.join(ps, on="product_id"), test.join(ps, on="product_id")
    gmean = float(train["ln_q"].mean())
    train["y_dm"] = train["ln_q"] - train["prod_mean_qty"]
    base = test["prod_mean_qty"].fillna(gmean).to_numpy()
    for df in (train, test):
        df["rel_price"] = df["ln_p"] - df["prod_base_price"]
    cats = [c for c in ["category", "country", "seg_T10", "price_list"] if c in d]
    for c in cats:
        k = pd.Categorical(pd.concat([train[c], test[c]])).categories
        train[c] = pd.Categorical(train[c], categories=k); test[c] = pd.Categorical(test[c], categories=k)
    BASE = (["prod_base_price", "prod_n_lines", "Month", "DayOfWeek", "IsQ4"]
            + [c for c in ["category", "country", "home_market"] if c in d])
    PRICE = BASE + ["ln_p", "rel_price"]
    SEG = PRICE + [c for c in ["seg_T10", "n_prior_invoices"] if c in d]
    params = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_child_samples=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=seed, verbose=-1)
    cut = split_date - pd.DateOffset(months=2)  # time-held-out slice inside Year1, only to pick n rounds (as original)
    tr, va = train[train["date"] < cut], train[train["date"] >= cut]

    def fit(feats):
        m = lgb.train(params, lgb.Dataset(tr[feats], tr["y_dm"]), 2000, valid_sets=[lgb.Dataset(va[feats], va["y_dm"])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
        best = max(int(m.best_iteration), 1)
        return lgb.train(params, lgb.Dataset(train[feats], train["y_dm"]), best), best

    preds, iters = {"B0 product-mean": base}, {}
    m_lin = smf.ols("y_dm ~ 0 + rel_price:C(category)", data=train.dropna(subset=["rel_price"])).fit()
    te = test.copy(); te["rel_price"] = te["rel_price"].fillna(0.0)
    preds["B1 log-log (category slopes)"] = base + m_lin.predict(te).to_numpy()
    for name, feats in [("G0 LightGBM no row-level price", BASE), ("G1 LightGBM + price", PRICE),
                        ("G2 LightGBM + price + prior segment", SEG)]:
        mdl, best = fit(feats)
        iters[name] = best
        preds[name] = base + mdl.predict(test[feats], num_iteration=best)
    y, seen = test["ln_q"].to_numpy(), test["prod_mean_qty"].notna().to_numpy()
    rows = []
    for name, p in preds.items():
        for subset, mask in [("seen products", seen), ("all test rows", np.ones(len(test), bool))]:
            e = y[mask] - p[mask]
            rows.append(dict(model=name, subset=subset, n=int(mask.sum()), best_iter=iters.get(name, np.nan),
                             rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                             r2=float(1 - np.sum(e ** 2) / np.sum((y[mask] - y[mask].mean()) ** 2))))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- the whole protocol
def run_protocol(lines: pd.DataFrame, history: pd.DataFrame, split_date, dataset: str, home_market=None,
                 learned_breaks=None, with_prediction=True):
    """Run the common methodology on one dataset's lines (standard format + category).
    Returns (slopes table, decomposition table, prediction table, ablation table)."""
    d = add_features(lines)
    d["period"] = np.where(d["date"] < split_date, "Year1", "Year2")
    d["is_q4"] = pd.to_datetime(d["date"]).dt.month.isin([10, 11, 12]).astype(int)
    if home_market is not None and "country" in d:
        d["home_market"] = (d["country"] == home_market).astype(int)
    if d["buyer_id"].notna().any():
        d = buyer_segments(d, history)
    slopes = [dict(spec=r["metric"], beta=r["value"], se_cluster=r["se_cluster"], n=r["n"], family="headline")
              for r in headline(d) if "slope" in r["metric"]]
    dec = pd.DataFrame(headline(d))
    dec["family"] = "decomposition (common tiers)"
    adapt = pd.DataFrame(adaptive_tiers(d))
    if learned_breaks is not None:
        adapt = pd.concat([adapt, pd.DataFrame(adaptive_tiers(d, learned_breaks))], ignore_index=True)
    panel = weekly_panel(d)
    slopes += price_definitions(panel)
    het_cols = ["category", "period", "is_q4"] + [c for c in ["seg_T6", "seg_T10", "seg_T20", "home_market",
                                                              "income_group", "household_group"] if c in d]
    for col in het_cols:
        slopes += heterogeneity(d, "ln_q", "ln_p", ["product_id"], col, "L1 line | product FE")
    slopes = pd.DataFrame(slopes)
    slopes.insert(0, "dataset", dataset)
    pred = prediction_comparison(d, split_date) if with_prediction else pd.DataFrame()
    if len(pred):
        pred.insert(0, "dataset", dataset)
    # Design B: methodological ablations, each removing or changing one component
    v = dec.set_index("metric")["value"]
    sl = slopes.set_index("spec")["beta"] if "spec" in slopes else pd.Series(dtype=float)
    wdefs = slopes[slopes["family"] == "price definitions"]["beta"] if len(slopes) else pd.Series(dtype=float)
    abl = [dict(ablation="A0 full methodology", result="L2 slope and its tier share",
                value=f"{v.get('L2 slope (product x month FE)', np.nan):.3f}; share {v.get('D2 schedule share of L2 slope', np.nan):.3f}"),
           dict(ablation="A1 remove the tier decomposition", result="the slope alone conceals its tier share",
                value=f"{v.get('L2 slope (product x month FE)', np.nan):.3f} (share not visible)"),
           dict(ablation="A2 remove large-quantity lines", result="small-line slope S1 (qty <= 5)",
                value=f"{v.get('S1 slope (lines qty <= 5, product x month FE)', np.nan):.3f}"),
           dict(ablation="A3 one price definition only", result="range across W1-W7",
                value=f"{wdefs.min():.3f} to {wdefs.max():.3f}" if len(wdefs) else "n/a"),
           dict(ablation="A4 remove product-month effects", result="L1 (product FE) vs L2 (product x month FE)",
                value=f"{v.get('L1 slope (product FE)', np.nan):.3f} vs {v.get('L2 slope (product x month FE)', np.nan):.3f}")]
    seg_rows = slopes[slopes.get("group_col", pd.Series(dtype=str)) == "seg_T10"] if "group_col" in slopes else pd.DataFrame()
    abl.append(dict(ablation="A5 remove historical segmentation", result="one slope vs T10 segment slopes",
                    value="; ".join(f"{r['group']}: {r['beta']:.3f}" for _, r in seg_rows.dropna(subset=["beta"]).iterrows())
                    if len(seg_rows) else "no buyer history"))
    if len(pred):
        pr = pred[pred["subset"] == "seen products"].set_index("model")["rmse"]
        abl.append(dict(ablation="A6 remove row-level price from LightGBM", result="Year2 RMSE G0 vs G1 (seen products)",
                        value=f"{pr.get('G0 LightGBM no row-level price', np.nan):.4f} vs {pr.get('G1 LightGBM + price', np.nan):.4f}"))
    abl = pd.DataFrame(abl)
    abl.insert(0, "dataset", dataset)
    dec = pd.concat([dec, adapt], ignore_index=True)
    dec.insert(0, "dataset", dataset)
    return slopes, dec, pred, abl

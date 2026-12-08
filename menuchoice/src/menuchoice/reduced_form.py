"""Phase 2: the original study's reduced-form analysis, on the standard line format.

The estimators are ported unchanged from the original common.py / 11_elasticity_models.py /
13_diagnostics.py: fixed effects absorbed by alternating projections, OLS on demeaned data,
standard errors clustered by product.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

TIER_BINS = [0, 1, 5, 11, 23, 99, np.inf]
TIER_LABELS = ["1", "2-5", "6-11", "12-23", "24-99", "100+"]
SMALL_LINE_MAX = 5  # S1 keeps lines with quantity <= 5


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["ln_q"] = np.log(d["quantity"])
    d["ln_p"] = np.log(d["unit_price"])
    d["year_month"] = pd.to_datetime(d["date"]).dt.to_period("M").astype(str)
    d["prod_month"] = d["product_id"] + "|" + d["year_month"]
    d["tier"] = pd.cut(d["quantity"], TIER_BINS, labels=TIER_LABELS).astype(str)
    return d


def demean_fe(df, cols, fe_cols, tol=1e-10, max_iter=500):
    """Absorb fixed effects by alternating projections (exact on unbalanced panels)."""
    codes = [pd.factorize(df[f])[0] for f in fe_cols]
    counts = [np.bincount(c) for c in codes]
    out = {}
    for col in cols:
        x = df[col].to_numpy(dtype=float).copy()
        for _ in range(max_iter):
            x_prev = x.copy()
            for c, n in zip(codes, counts):
                x = x - (np.bincount(c, weights=x) / n)[c]
            if np.max(np.abs(x - x_prev)) < tol:
                break
        out[col] = x
    return pd.DataFrame(out, index=df.index)


def fe_ols(df, y, xs, fe_cols, cluster="product_id"):
    """OLS of y on xs after absorbing fe_cols; SEs clustered by `cluster`. Returns a list of dicts."""
    d = demean_fe(df, [y] + xs, fe_cols)
    groups = pd.factorize(df[cluster])[0]
    fit = sm.OLS(d[y], d[xs]).fit(cov_type="cluster", cov_kwds={"groups": groups})
    return [dict(term=t, beta=float(fit.params[t]), se_cluster=float(fit.bse[t]),
                 n=int(fit.nobs), n_clusters=int(df[cluster].nunique())) for t in xs]


def headline(df: pd.DataFrame) -> list:
    """L1, L2, S1 and the D2 tier decomposition. Returns tidy rows (metric, value, se, n)."""
    d = add_features(df)
    rows = []

    def add(metric, value, se=np.nan, n=len(d), note=""):
        rows.append(dict(metric=metric, value=value, se_cluster=se, n=n, note=note))

    add("lines", len(d)); add("products", d["product_id"].nunique())
    for name, fe in [("L1 slope (product FE)", ["product_id"]), ("L2 slope (product x month FE)", ["prod_month"])]:
        r = fe_ols(d, "ln_q", ["ln_p"], fe)[0]
        add(name, r["beta"], r["se_cluster"], r["n"])
    small = d[d["quantity"] <= SMALL_LINE_MAX]
    r = fe_ols(small, "ln_q", ["ln_p"], ["prod_month"])[0]
    add("S1 slope (lines qty <= 5, product x month FE)", r["beta"], r["se_cluster"], r["n"])

    # D2 (the original): fixed effect = product x month.
    # D2b (new): fixed effect = product x month x price list, so the guest / registered price gap
    # cannot enter the "schedule" part. Guests pay about twice the registered price and buy small
    # quantities, so D2 mixes the quantity menu with the price list; D2b separates them.
    d["prod_month_list"] = d["prod_month"] + "|" + d["price_list"]
    for label, fe in [("D2", "prod_month"), ("D2b", "prod_month_list")]:
        if label == "D2b":
            r = fe_ols(d, "ln_q", ["ln_p"], [fe])[0]
            add("L2b slope (product x month x price list FE)", r["beta"], r["se_cluster"], r["n"])
        for metric, value, se, n, note in tier_decomposition(d, fe):
            add(f"{label} {metric}", value, se, n, note)
    return rows


def tier_decomposition(d: pd.DataFrame, fe: str):
    """Split fe-demeaned log price into its tier mean (pooled over all fe cells) and the residual.
    The tier mean is the projection on tier dummies, so the parts are orthogonal and
    beta = w * beta_schedule + (1 - w) * beta_residual exactly (Eq. 3)."""
    p = d["ln_p"] - d.groupby(fe)["ln_p"].transform("mean")
    x = pd.DataFrame({"ln_q": d["ln_q"], "p_schedule": p.groupby(d["tier"]).transform("mean"),
                      fe: d[fe], "product_id": d["product_id"]})
    x["p_residual"] = p - x["p_schedule"]
    w = float((x["p_schedule"] ** 2).sum() / (p ** 2).sum())
    res = {r["term"]: r for r in fe_ols(x, "ln_q", ["p_schedule", "p_residual"], [fe])}
    c_s, c_r = w * res["p_schedule"]["beta"], (1 - w) * res["p_residual"]["beta"]
    n = len(d)
    out = [("beta schedule", res["p_schedule"]["beta"], res["p_schedule"]["se_cluster"], n, ""),
           ("beta residual", res["p_residual"]["beta"], res["p_residual"]["se_cluster"], n, ""),
           ("weight w (schedule share of price variance)", w, np.nan, n, ""),
           ("contribution schedule", c_s, np.nan, n, ""),
           ("contribution residual", c_r, np.nan, n, ""),
           ("schedule share of L2 slope", c_s / (c_s + c_r), np.nan, n, "accounting result, not behavioural")]
    # tiers in quantity order (works for the paper's common tiers and for any adaptive tiering)
    tier_pct = p.groupby(d["tier"]).mean()
    order = d.groupby("tier")["quantity"].min().sort_values().index
    first = order[0]
    for t in order[1:]:
        out.append((f"tier price vs tier {first}, % (tier {t})", 100 * (np.exp(tier_pct[t] - tier_pct[first]) - 1),
                    np.nan, int((d["tier"] == t).sum()), ""))
    return out

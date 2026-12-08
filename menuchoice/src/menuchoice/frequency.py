"""The purchase-frequency margin: does the menu change HOW OFTEN a buyer orders a product, not only how much?

The quantity model is conditional on a purchase. Demand theory links the two margins through the
inclusive value of the quantity choice (the logit log-sum; McFadden 1978; Hanemann 1984 for the
discrete-continuous structure):

    IV_c = log sum_q exp U_c(q)          how attractive buying is in cell c (product x month x price list)
    P(buyer b orders product j in month t) = pair_bj + month_t + lambda * IV_c

lambda > 0 means buyers order more often when the month's menu is more attractive. Under the within
design IV moves between months only through the menu's deviation from the product's own average, so
lambda rests on the same variation as alpha. Estimated as a linear probability model with buyer x product
and month fixed effects, standard errors clustered by product.

The panel avoids conditioning on the outcome it explains: buyer x product pairs are those bought in
year 1; the panel covers year 2, every month in which the buyer placed any order (so the buyer was
shopping), and the product was sold to someone (so a menu exists for it that month).

Combined counterfactual, per buyer-product-month: expected units = P(order) x E[units | order].
"""
import numpy as np
import pandas as pd
import torch

from .common_method import fe_fit


@torch.no_grad()
def cell_effects(model, a: float) -> pd.DataFrame:
    """Per cell: inclusive value and expected units under the actual menu and under the flat price
    (the baseline-expenditure-preserving flattening of counterfactual.flatten)."""
    d = model.data
    q = model.q
    abs_p = torch.tensor(d.abs_price, dtype=q.dtype, device=q.device)
    rel_p = torch.tensor(d.rel_price, dtype=q.dtype, device=q.device)
    U0 = model.utility(model.params, a)
    P0 = torch.softmax(U0, 1)
    q0 = (P0 * q).sum(1)
    c = (P0 * q * abs_p).sum(1) / q0
    rel_flat = (c / (abs_p[:, 0] / rel_p[:, 0]))[:, None]
    U1 = model.utility(model.params, a, cost=rel_flat * q)
    P1 = torch.softmax(U1, 1)
    return pd.DataFrame({"cell": d.cells["cell"].to_numpy(),
                         "iv": torch.logsumexp(U0, 1).cpu().numpy(),
                         "iv_flat": torch.logsumexp(U1, 1).cpu().numpy(),
                         "eq": q0.cpu().numpy(), "eq_flat": (P1 * q).sum(1).cpu().numpy(),
                         "a_c": d.cells["a_c"].to_numpy()})


def purchase_panel(lines: pd.DataFrame, split_date, price_list: str = "registered") -> pd.DataFrame:
    """Year-2 buyer x product x month panel of identified buyers (see module docstring)."""
    reg = lines[lines["buyer_id"].notna() & (lines["price_list"] == price_list)].copy()
    reg["month"] = pd.to_datetime(reg["date"]).dt.to_period("M").astype(str)
    y1, y2 = reg[reg["date"] < split_date], reg[reg["date"] >= split_date]
    pairs = y1[["buyer_id", "product_id"]].drop_duplicates()
    active = y2[["buyer_id", "month"]].drop_duplicates()
    panel = pairs.merge(active, on="buyer_id")
    bought = y2.groupby(["buyer_id", "product_id", "month"]).size().rename("n_orders").reset_index()
    panel = panel.merge(bought, on=["buyer_id", "product_id", "month"], how="left")
    panel["buy"] = panel["n_orders"].notna().astype(float)
    panel["cell"] = panel["product_id"].astype(str) + "|" + panel["month"] + "|" + price_list
    panel["pair"] = panel["buyer_id"].astype(str) + "|" + panel["product_id"].astype(str)
    return panel.drop(columns="n_orders")


def estimate(panel: pd.DataFrame, effects: pd.DataFrame, regressor: str = "iv"):
    """Linear probability model of ordering on `regressor`, pair and month fixed effects."""
    d = panel.merge(effects, on="cell", how="inner")
    fit, _ = fe_fit(d, "buy", [regressor], ["pair", "month"], cluster="product_id")
    return d, float(fit.params[regressor]), float(fit.bse[regressor])


def combined_counterfactual(d: pd.DataFrame, lam: float) -> dict:
    """Expected units per buyer-product-month, actual menu vs flat price, with and without the
    frequency response. Probabilities are clipped to [0, 1] after the linear shift."""
    p0 = d["buy"].mean()
    # each row's baseline probability: its pair's year-2 ordering rate (the fixed effects' level), shifted
    rate = d.groupby("pair")["buy"].transform("mean")
    p1 = np.clip(rate + lam * (d["iv_flat"] - d["iv"]), 0, 1)
    u0 = (rate * d["eq"]).mean()
    u_q_only = (rate * d["eq_flat"]).mean()
    u_both = (p1 * d["eq_flat"]).mean()
    return {"rows": len(d), "baseline P(order)": p0, "flat P(order)": float(p1.mean()),
            "change P(order) %": 100 * (p1.mean() / rate.mean() - 1),
            "change units, quantity margin only %": 100 * (u_q_only / u0 - 1),
            "change units, quantity and frequency %": 100 * (u_both / u0 - 1)}

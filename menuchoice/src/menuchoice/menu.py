"""Stage 1 of the pilot: a frozen all-unit step menu on the paper's six tiers.

For product j, month t and price list l (a "cell"):

    log p_c(q) = a_c + delta_j[k(q)],   k(q) = tier of q,   delta_j[0] = 0,
    delta_j non-increasing in k (unit price never rises with quantity).

a_c is free for every cell (no smoothing over time), so discrete price changes between
months reach the choice model intact. delta_j is shrunk towards its category's profile
with weight kappa, then made non-increasing by weighted isotonic regression (PAVA).
Fitted to observed prices only; quantities enter only through which tier a line is in.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

TIER_EDGES = np.array([1, 2, 6, 12, 24, 100])  # first quantity of each tier
N_TIERS = len(TIER_EDGES)


def tier_of(q):
    """Tier index 0..5 for quantities (works for non-integer tail nodes too)."""
    return np.searchsorted(TIER_EDGES, np.asarray(q, dtype=float), side="right") - 1


def cell_key(df: pd.DataFrame) -> pd.Series:
    ym = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    return df["product_id"].astype(str) + "|" + ym + "|" + df["price_list"].astype(str)


def pava_nonincreasing(y, w):
    """Weighted isotonic regression, non-increasing. Small arrays (6 tiers)."""
    blocks = [[float(v), float(wt), 1] for v, wt in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:  # violation: later tier dearer
            v1, w1, n1 = blocks[i]
            v2, w2, n2 = blocks[i + 1]
            blocks[i] = [(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[v] * n for v, _, n in blocks])


@dataclass
class StepMenu:
    delta: pd.DataFrame      # product_id x tier (0..5), log-price step relative to tier 0
    category_profile: pd.DataFrame  # category x tier, the shrinkage target
    pbar: pd.Series          # product_id -> median unit price in the fitting data
    kappa: float

    def delta_for(self, product_ids, categories):
        """delta rows for products; unseen products get their category profile."""
        d = self.delta.reindex(product_ids)
        missing = d.isna().any(axis=1).to_numpy()
        if missing.any():
            d.iloc[missing] = self.category_profile.reindex(np.asarray(categories)[missing]).to_numpy()
        return d.to_numpy()

    def cell_levels(self, lines: pd.DataFrame) -> pd.Series:
        """a_c for every cell in `lines`, holding delta fixed: mean of log p - delta."""
        k = tier_of(lines["quantity"].to_numpy())
        dl = self.delta_for(lines["product_id"].to_numpy(), lines["category"].to_numpy())
        resid = np.log(lines["unit_price"].to_numpy()) - dl[np.arange(len(lines)), k]
        return pd.Series(resid, index=lines.index).groupby(lines["cell"].to_numpy()).mean()


def fit_step_menu(lines: pd.DataFrame, kappa: float = 20.0, n_iter: int = 25) -> StepMenu:
    """lines need: product_id, category, cell, quantity, unit_price."""
    lnp = np.log(lines["unit_price"].to_numpy())
    k = tier_of(lines["quantity"].to_numpy())
    prod_codes, prods = pd.factorize(lines["product_id"])
    cell_codes, _ = pd.factorize(lines["cell"])
    cat_of_prod = lines.groupby("product_id")["category"].first().reindex(prods).to_numpy()
    cats, cat_codes_prod = np.unique(cat_of_prod, return_inverse=True)
    P, G = len(prods), len(cats)
    jk = prod_codes * N_TIERS + k
    n_jk = np.bincount(jk, minlength=P * N_TIERS).reshape(P, N_TIERS)
    gk = cat_codes_prod[prod_codes] * N_TIERS + k
    n_gk = np.bincount(gk, minlength=G * N_TIERS).reshape(G, N_TIERS)
    delta = np.zeros((P, N_TIERS))
    for _ in range(n_iter):
        resid_a = lnp - delta[prod_codes, k]
        a_c = np.bincount(cell_codes, resid_a) / np.bincount(cell_codes)
        r = lnp - a_c[cell_codes]
        m_jk = np.bincount(jk, r, minlength=P * N_TIERS).reshape(P, N_TIERS) / np.maximum(n_jk, 1)
        m_gk = np.bincount(gk, r, minlength=G * N_TIERS).reshape(G, N_TIERS) / np.maximum(n_gk, 1)
        prof = m_gk - m_gk[:, :1]
        prof = np.vstack([pava_nonincreasing(prof[g], n_gk[g] + 1.0) for g in range(G)])
        prof -= prof[:, :1]
        target = prof[cat_codes_prod]
        # A product's tier means carry an arbitrary level (absorbed by a_c). Align them to the
        # category profile by the count-weighted mean gap, then shrink towards the profile.
        shift = (n_jk * (m_jk - target)).sum(axis=1) / np.maximum(n_jk.sum(axis=1), 1)
        own = m_jk - shift[:, None]
        shr = (n_jk * own + kappa * target) / (n_jk + kappa)
        shr = np.where(n_jk > 0, shr, target)
        delta = np.vstack([pava_nonincreasing(shr[p], n_jk[p] + kappa) for p in range(P)])
        delta -= delta[:, :1]
    pbar = lines.groupby("product_id")["unit_price"].median()
    return StepMenu(delta=pd.DataFrame(delta, index=prods), category_profile=pd.DataFrame(prof, index=cats),
                    pbar=pbar, kappa=kappa)

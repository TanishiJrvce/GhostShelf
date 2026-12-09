"""The economics layer: what the fitted model says in the language of industrial organisation.

1. Price elasticity of quantity per purchase, by buyer segment: the % change in expected units when a
   product's price LEVEL rises 1% in a month (the variation the within design identifies), menu shape fixed.
2. Who gains from quantity discounts: consumer surplus (Small-Rosen / Train logit log-sum, in pounds) and
   seller revenue per purchase, actual menu versus the expenditure-preserving flat price.
3. Bunching at the learned price breaks (Saez 2010; Kleven 2016): excess purchases exactly at a break and
   missing purchases just below it, against a smooth counterfactual fitted outside the window.
4. Dominated quantities: under an all-unit menu some quantities cost more in total than a larger one; how
   often buyers choose them, observed versus predicted by the model.
All are conditional on a purchase (how much is bought when the product is bought), as the model is.
"""
import numpy as np
import pandas as pd
import torch

from .choice_net import DEVICE, T32, Batchable, ChoiceNet


@torch.no_grad()
def elasticity_and_welfare(model: ChoiceNet, data: Batchable, abs_price, pbar, labels, h=0.01, batch=16384):
    """Per segment: price elasticity of E[q]; consumer-surplus and revenue change per purchase when the
    menu is replaced by the expenditure-preserving flat price (positive = the discounts' benefit).
    abs_price: cells x O (pounds); pbar: cells (pounds) - the price normaliser of the cost term."""
    states = None   # buyer states are computed per batch inside the model
    q = model.q
    pb_t = torch.tensor(pbar, dtype=T32, device=DEVICE)
    out = {k: [] for k in ("eq0", "eq_up", "cs_gain", "rev_gain", "alpha")}
    for s in range(0, data.n, batch):
        idx = torch.arange(s, min(s + batch, data.n), device=DEVICE)
        c = data.cell[idx]
        U0, alpha = model.utility(data, idx, states)
        P0 = torch.softmax(U0, 1)
        eq0 = (P0 * q).sum(1)
        # 1% higher price level this month: cost scales by (1+h); the unit's long-run average is unchanged
        U1, _ = model.utility(data, idx, states, cost_override=model.cost[c] * (1 + h))
        eq1 = (torch.softmax(U1, 1) * q).sum(1)
        # flat-price counterfactual (expenditure-preserving at the baseline basket)
        p = abs_price[c]
        cflat = (P0 * q * p).sum(1) / eq0
        Uf, _ = model.utility(data, idx, states, cost_override=(cflat / pb_t[c])[:, None] * q)
        Pf = torch.softmax(Uf, 1)
        # consumer surplus: (logsum_actual - logsum_flat) / alpha, in cost units (spend / pbar) -> pounds
        cs = (torch.logsumexp(U0, 1) - torch.logsumexp(Uf, 1)) / alpha.clamp_min(1e-6) * pb_t[c]
        rev = (P0 * q * p).sum(1) - (Pf * q * cflat[:, None]).sum(1)
        for k, v in (("eq0", eq0), ("eq_up", eq1), ("cs_gain", cs), ("rev_gain", rev), ("alpha", alpha)):
            out[k].append(v.double().cpu().numpy())
    o = {k: np.concatenate(v) for k, v in out.items()}
    rows = []
    for name in ["all"] + [x for x in ["Guest", "New", "Retail-like", "Wholesale-like"] if (labels == x).any()]:
        m = np.ones(len(labels), bool) if name == "all" else labels == name
        rows.append(dict(segment=name, purchases=int(m.sum()), mean_alpha=float(o["alpha"][m].mean()),
                         price_elasticity_of_quantity=float(np.log(o["eq_up"][m].mean() / o["eq0"][m].mean()) / np.log(1 + h)),
                         consumer_surplus_from_discounts_gbp=float(o["cs_gain"][m].mean()),
                         revenue_from_discounts_gbp=float(o["rev_gain"][m].mean()),
                         expected_units_per_purchase=float(o["eq0"][m].mean())))
    return pd.DataFrame(rows)


def bunching(lines: pd.DataFrame, breaks: pd.DataFrame, window=2, poly=5, fit_span=(0.5, 2.0)):
    """Bunching at each active learned break b of each group (registered price list where it exists).
    Counterfactual: a degree-`poly` polynomial in log q fitted to log counts over [b*0.5, b*2], excluding
    [b-window, b]. Excess = observed at b / counterfactual at b; missing = observed / counterfactual
    just below. Breaks that coincide with a round number are flagged: there, round-number and
    price-break bunching cannot be told apart (stated in the design)."""
    rows = []
    for _, r in breaks[breaks["active"]].iterrows():
        g = lines[(lines["category"] + " | " + lines["price_list"]) == r["group"]]
        b = int(r["at_units"]) if "at_units" in r and pd.notna(r["at_units"]) else int(r["from_unit"])
        lo, hi = max(1, int(np.floor(b * fit_span[0]))), int(np.ceil(b * fit_span[1]))
        if b < 3 or hi - lo < 8:
            continue
        cnt = g["quantity"].round().astype(int).value_counts().reindex(range(lo, hi + 1), fill_value=0)
        x = np.log(cnt.index.to_numpy(float))
        excl = (cnt.index >= b - window) & (cnt.index <= b)
        fit_mask = ~excl & (cnt.to_numpy() > 0)
        if fit_mask.sum() < poly + 3:
            continue
        coef = np.polyfit(x[fit_mask], np.log(cnt.to_numpy()[fit_mask]), poly)
        cf = np.exp(np.polyval(coef, x))
        at = cnt.index == b
        below = (cnt.index >= b - window) & (cnt.index < b)
        rows.append(dict(group=r["group"], break_at=b, median_step_pct=r["median_step_pct"],
                         observed_at_break=int(cnt[at].sum()), counterfactual_at_break=float(cf[at].sum()),
                         excess_ratio=float(cnt[at].sum() / max(cf[at].sum(), 1e-9)),
                         below_ratio=float(cnt[below].sum() / max(cf[below].sum(), 1e-9)),
                         round_number=b % 5 == 0 or b % 6 == 0))
    return pd.DataFrame(rows)


@torch.no_grad()
def dominated_choices(model: ChoiceNet, data: Batchable, abs_price, grid, batch=16384):
    """Share of purchases at quantities whose TOTAL outlay exceeds that of some larger quantity on the
    same menu (only possible under all-unit discounts): observed, and as predicted by the model."""
    q = torch.tensor(grid.q, dtype=T32, device=DEVICE)
    ints = torch.tensor(~grid.is_tail, device=DEVICE)
    states = None   # buyer states are computed per batch inside the model
    obs = pred = 0.0
    for s in range(0, data.n, batch):
        idx = torch.arange(s, min(s + batch, data.n), device=DEVICE)
        outlay = abs_price[data.cell[idx]] * q                                   # B x O total cost
        # dominated: some larger quantity costs no more (reverse cumulative minimum over larger q)
        rev_min = torch.flip(torch.cummin(torch.flip(outlay, [1]), 1).values, [1])
        nxt = torch.cat([rev_min[:, 1:], torch.full_like(rev_min[:, :1], float("inf"))], 1)
        dom = (nxt < outlay - 1e-6) & ints
        opt = data.opt[idx]
        dom_opt = dom[:, :grid.q_max]
        obs += float(dom_opt.gather(1, torch.clamp(opt, max=grid.q_max - 1)[:, None]).squeeze(1)[opt < grid.q_max].sum())
        U, _ = model.utility(data, idx, states)
        pred += float((torch.softmax(U, 1) * dom).sum())
    return dict(observed_share_dominated=obs / data.n, predicted_share_dominated=pred / data.n)


@torch.no_grad()
def exact_elasticity(model, a: float, h: float = 0.01) -> dict:
    """Price elasticity of expected units per purchase from the exact model (ChoiceModel, within design):
    every cell's price level rises by h this month while the unit's average over months is unchanged,
    which is the variation the within design identifies. Purchase-weighted over cells."""
    q = model.q
    n = model.n[:, None]
    e0 = float((n * model.probabilities(a) * q).sum() / model.N)
    e1 = float((n * model.probabilities(a, cost=model.cost * (1 + h)) * q).sum() / model.N)
    return dict(expected_units=e0, price_elasticity_of_quantity=float(np.log(e1 / e0) / np.log(1 + h)))

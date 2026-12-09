"""Baseline-expenditure-preserving menu flattening (the headline counterfactual).

For each cell, the flat price is the baseline quantity-weighted unit price

    c = E_baseline[spend] / E_baseline[q],

which would keep spending unchanged if quantities did not move. c is fixed BEFORE choices
adjust (no fixed point). Choices then adjust with a and f held fixed. Everything is per
modelled purchase: the model says nothing about how often buyers order.
"""
import numpy as np
import torch

from .choice import ChoiceModel


def flatten(model: ChoiceModel, a: float, rare_options: np.ndarray):
    """rare_options: bool over grid.q, quantities rarely seen in training (tail included).
    Returns dict of purchase-weighted averages, baseline vs flattened."""
    d = model.data
    q = model.q
    abs_p = torch.tensor(d.abs_price, dtype=q.dtype, device=q.device)
    rel_p = torch.tensor(d.rel_price, dtype=q.dtype, device=q.device)
    P0 = model.probabilities(a)
    spend0 = (P0 * q * abs_p).sum(1)
    q0 = (P0 * q).sum(1)
    c = spend0 / q0                                   # baseline quantity-weighted unit price
    rel_flat = (c / (abs_p[:, 0] / rel_p[:, 0]))[:, None]  # c / pbar_j
    P1 = model.probabilities(a, cost=rel_flat * q)
    w = model.n / model.n.sum()
    rare = torch.tensor(rare_options, device=q.device)
    out = {}
    for name, P, price in [("baseline", P0, abs_p), ("flat", P1, c[:, None])]:
        out[f"{name} E[log q]"] = float((w * (P * torch.log(q)).sum(1)).sum())
        out[f"{name} E[q]"] = float((w * (P * q).sum(1)).sum())
        out[f"{name} E[spend]"] = float((w * (P * q * price).sum(1)).sum())
        out[f"{name} P(rare quantity)"] = float((w * P[:, rare].sum(1)).sum())
    for m in ["E[log q]", "E[q]", "E[spend]", "P(rare quantity)"]:
        out[f"change {m}"] = out[f"flat {m}"] - out[f"baseline {m}"]
    out["change E[q] %"] = 100 * out["change E[q]"] / out["baseline E[q]"]
    out["change E[spend] %"] = 100 * out["change E[spend]"] / out["baseline E[spend]"]
    return out

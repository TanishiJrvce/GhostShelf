"""Known-truth simulation for the pilot (a V1 smoke check, not the 200-dataset gate).

Real cells, real menus and real purchase counts are kept; quantities are redrawn from the
model with a chosen true a, and prices are redrawn from the true menu plus noise. The whole
procedure (Stage 1 menu fit, then Stage 2) is then re-run on the simulated lines, exactly as
on real data. The true pack sizes are never given to the fit: f only has its fixed terms.
"""
import numpy as np
import pandas as pd

from .choice import ChoiceModel


def simulate_lines(model: ChoiceModel, a_true: float, rng, price_noise: float = 0.03) -> pd.DataFrame:
    d, g = model.data, model.data.grid
    P = model.probabilities(a_true).cpu().numpy().astype(float)
    P /= P.sum(1, keepdims=True)
    n = d.cells["n"].to_numpy()
    ints, tails = np.where(~g.is_tail)[0], np.where(g.is_tail)[0]
    q_all, cell_all, col_all = [], [], []
    for c in range(len(n)):
        draws = rng.choice(len(g.q), size=n[c], p=P[c])
        q = g.q[draws].copy()
        t = np.isin(draws, tails)
        if t.any():  # a tail draw becomes a whole quantity above q_max
            q[t] = np.clip(np.round(q[t]), g.q_max + 1, g.q_top)
        q_all.append(q); cell_all.append(np.full(n[c], c)); col_all.append(np.where(t, tails[-1] if len(tails) else 0, draws))
    q = np.concatenate(q_all); c = np.concatenate(cell_all); col = np.concatenate(col_all)
    price = d.abs_price[c, col] * np.exp(rng.normal(0, price_noise, len(q)))
    cells = d.cells.iloc[c]
    return pd.DataFrame({"cell": cells["cell"].to_numpy(), "product_id": cells["product_id"].to_numpy(),
                         "category": cells["category"].to_numpy(), "price_list": cells["price_list"].to_numpy(),
                         "quantity": q, "unit_price": price})

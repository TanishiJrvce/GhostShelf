"""MenuChoice Stage 1, full version: the menu network.

For a cell c (product j, month t, price list l) and unit u = (j, l) in group g = (category, l):

    marginal unit price   m_c(i) = exp(a_c) * s_u(i),
    step shape            log s_u(i) = - sum_k d_{u,k} * sigmoid((log i - log b_{g,k}) / tau)

* breakpoints b_{g,k}: LEARNED per group, kept in increasing order (each = previous + softplus gap),
  initialised at the paper's tiers so the network starts from the original study's assumption;
* step sizes d_{u,k} >= 0 (softplus): learned per unit, shrunk towards the group's mean steps, with
  an L1 penalty that switches unused steps off;
* temperature tau: annealed from soft to sharp, so the steps end up as a readable price list;
* menu type, chosen per group by held-out likelihood:
    all-unit     p_c(q) = m_c(q)                    (the lower price applies to every unit)
    incremental  p_c(q) = (1/q) sum_{i<=q} m_c(i)   (the lower price applies past the break only)
* a_c: a free level for every cell, so month-to-month price changes are kept intact;
* fit: Student-t likelihood (nu = 4) on observed log prices, robust to the high-price outliers.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .choice import DEVICE, DTYPE

INIT_BREAKS = [2, 6, 12, 24, 48, 100]   # the paper's tier starts, plus 48 as a spare
Q_CAP = 3000                             # shapes are tabulated for 1..Q_CAP units
NU = 4.0


class MenuNet(torch.nn.Module):
    def __init__(self, n_cells, n_units, n_groups, unit_group, a_init, q_hi, menu_type="all_unit",
                 n_breaks=len(INIT_BREAKS)):
        """q_hi: per group, the largest quantity a break may sit at (a high percentile of that group's
        observed orders). Breaks are kept inside [2, q_hi]: a break at 1 unit applies to every purchase and
        cannot be told apart from the price level, and a break beyond the observed orders touches no
        purchase, so its step would be unidentified noise. Within the range they stay strictly ordered."""
        super().__init__()
        self.menu_type = menu_type
        self.unit_group = unit_group
        self.a = torch.nn.Parameter(torch.tensor(a_init, dtype=DTYPE, device=DEVICE))
        self.lo = float(np.log(1.5))                                  # sigmoid centre for a break at 2 units
        hi = np.log(np.maximum(np.asarray(q_hi, float), 3.0) + 0.5)
        self.hi = torch.tensor(hi, dtype=DTYPE, device=DEVICE)
        # initial breaks: the paper's tiers, placed inside each group's range, as fractions of the range
        init = np.log(np.array(INIT_BREAKS[:n_breaks], dtype=float) - 0.5)
        gaps = np.zeros((n_groups, n_breaks + 1))
        for g in range(n_groups):
            f = np.clip((init - self.lo) / (hi[g] - self.lo), 0.0, 1.0)
            f = np.maximum.accumulate(np.clip(f, 1e-3, 1 - 1e-3))
            inc = np.diff(np.concatenate([[0.0], f, [1.0]]))
            gaps[g] = np.log(np.maximum(inc, 1e-3))
        self.b_gaps = torch.nn.Parameter(torch.tensor(gaps, dtype=DTYPE, device=DEVICE))
        self.d_raw = torch.nn.Parameter(torch.full((n_units, n_breaks), -3.0, dtype=DTYPE, device=DEVICE))
        self.log_scale = torch.nn.Parameter(torch.full((n_groups,), np.log(0.05), dtype=DTYPE, device=DEVICE))
        self.i = torch.arange(1, Q_CAP + 1, dtype=DTYPE, device=DEVICE)
        self.group_rows = [(unit_group == g).nonzero(as_tuple=True)[0] for g in range(n_groups)]
        order = torch.cat(self.group_rows)
        self.inv_order = torch.empty_like(order)
        self.inv_order[order] = torch.arange(len(order), device=order.device)

    def log_breaks(self):
        """n_groups x K: strictly increasing, inside each group's [2 units, q_hi] range."""
        frac = torch.cumsum(torch.softmax(self.b_gaps, 1), 1)[:, :-1]
        return self.lo + (self.hi - self.lo)[:, None] * frac

    def steps(self):
        return F.softplus(self.d_raw)

    def log_shape(self, tau):
        """n_units x Q_CAP: log of the unit's relative price at 1..Q_CAP units (all-unit or incremental)."""
        lb = self.log_breaks()                                       # G x K
        sig = torch.sigmoid((torch.log(self.i)[None, None, :] - lb[:, :, None]) / tau)  # G x K x Q (small)
        d = self.steps()
        # one block per group (memory: one U x Q table), then put the rows back in unit order
        blocks = [-(d[self.group_rows[g]] @ sig[g]) for g in range(lb.shape[0])]
        log_s = torch.cat(blocks, 0)[self.inv_order]
        if self.menu_type == "all_unit":
            return log_s
        return torch.log(torch.cumsum(torch.exp(log_s), 1) / self.i)

    def log_price(self, cell, unit, q, tau):
        h = self.log_shape(tau)
        qi = (torch.clamp(torch.round(q), 1, Q_CAP) - 1).long()
        return self.a[cell] + h[unit, qi]


@dataclass
class LearnedMenu:
    """A fitted menu network, with the same interface the choice model uses."""
    net: MenuNet
    tau: float
    units: pd.Index
    groups: list
    unit_group_of: pd.Series        # unit -> group name
    cells: pd.Index
    pbar: pd.Series
    menu_type: dict = field(default_factory=dict)
    loss_by_type: dict = field(default_factory=dict)

    @torch.no_grad()
    def shapes(self):
        return self.net.log_shape(self.tau).cpu().numpy()

    def unit_index(self, lines):
        u = lines["product_id"].astype(str) + "|" + lines["price_list"].astype(str)
        return pd.Series(np.arange(len(self.units)), index=self.units).reindex(u).to_numpy()

    def cell_levels(self, lines: pd.DataFrame) -> pd.Series:
        """a_c for any lines (new months included), holding the learned shapes fixed."""
        h = self.shapes()
        ui = self.unit_index(lines)
        ok = ~np.isnan(ui)
        q = np.clip(np.round(lines["quantity"].to_numpy()), 1, Q_CAP).astype(int) - 1
        lh = np.full(len(lines), np.nan)
        lh[ok] = h[ui[ok].astype(int), q[ok]]
        resid = np.log(lines["unit_price"].to_numpy()) - lh
        return pd.Series(resid, index=lines.index).groupby(lines["cell"].to_numpy()).mean()

    def log_price_grid(self, cells: pd.DataFrame, q: np.ndarray) -> np.ndarray:
        """cells x len(q) log prices: a_c plus the unit's learned shape at each option q."""
        h = self.shapes()
        ui = self.unit_index(cells)
        qi = np.clip(np.round(q), 1, Q_CAP).astype(int) - 1
        out = np.full((len(cells), len(q)), np.nan)
        ok = ~np.isnan(ui)
        out[ok] = h[ui[ok].astype(int)][:, qi]
        return cells["a_c"].to_numpy()[:, None] + out

    @torch.no_grad()
    def breakpoints_table(self, merge_ratio: float = 1.10, lines: pd.DataFrame = None,
                          common_share: float = 0.001) -> pd.DataFrame:
        """The learned price list per group, as a reader would write it down.
        Breaks closer than `merge_ratio` (10%) describe one price step split across parameters that the
        data cannot tell apart (the price function is the same either way), so they are merged and their
        step sizes added product by product before taking the median product's step.
        With `lines`, each break is also placed where buyers meet it: a break is only identified up to
        the gap between quantities that are actually ordered (with orders at 72 and 96 and none between,
        any point in 73-96 fits equally), so `at_units` is the first commonly ordered quantity (at least
        `common_share` of the group's purchases) at or above the learned point."""
        lb = self.net.log_breaks().cpu().numpy()
        d = self.net.steps().cpu().numpy()
        ug = self.net.unit_group.cpu().numpy()
        rows = []
        common = {}
        if lines is not None:
            grp = lines["category"].astype(str) + " | " + lines["price_list"].astype(str)
            for name, qs in lines["quantity"].round().groupby(grp):
                vc = qs.value_counts(normalize=True)
                common[name] = np.sort(vc[vc >= common_share].index.to_numpy())
        for g, name in enumerate(self.groups):
            dg = d[ug == g]
            if not len(dg):
                continue
            b = np.exp(lb[g])                                   # break centres (units - 0.5)
            clusters, cur = [], [0]
            for k in range(1, len(b)):
                if b[k] / b[cur[-1]] < merge_ratio:
                    cur.append(k)
                else:
                    clusters.append(cur); cur = [k]
            clusters.append(cur)
            for ks in clusters:
                dk = dg[:, ks].sum(1)                           # total step of the merged break, per product
                frm = int(np.ceil(b[ks[0]]))
                cq = common.get(name, np.array([]))
                above = cq[cq >= frm]
                rows.append(dict(group=name, menu_type=self.menu_type.get(name, self.net.menu_type),
                                 from_unit=frm, at_units=int(above[0]) if len(above) else np.nan,
                                 median_step_pct=100 * (np.exp(-float(np.median(dk))) - 1),
                                 share_products_step_ge_1pct=float((np.exp(-dk) <= 0.99).mean()),
                                 merged_breaks=len(ks)))
        t = pd.DataFrame(rows)
        t["active"] = t["median_step_pct"] <= -1.0
        return t


def _prepare(lines):
    unit = lines["product_id"].astype(str) + "|" + lines["price_list"].astype(str)
    group = lines["category"].astype(str) + " | " + lines["price_list"].astype(str)
    cell_codes, cells = pd.factorize(lines["cell"])
    unit_codes, units = pd.factorize(unit)
    groups = sorted(group.unique())
    gpos = {g: i for i, g in enumerate(groups)}
    ug = pd.Series(group.to_numpy(), index=unit_codes).groupby(level=0).first().map(gpos).sort_index().to_numpy()
    return cell_codes, cells, unit_codes, units, groups, ug


def fit_menu_net(lines: pd.DataFrame, menu_type="all_unit", steps=3000, lr=0.05, l1=2.0, shrink=50.0,
                 tau_start=0.3, tau_end=0.03, holdout_frac=0.1, seed=0, verbose=True):
    """Fit one menu type. Returns (LearnedMenu, held-out negative log-likelihood per line)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cell_codes, cells, unit_codes, units, groups, ug = _prepare(lines)
    lnp = np.log(lines["unit_price"].to_numpy())
    a_init = pd.Series(lnp).groupby(cell_codes).mean().sort_index().to_numpy()
    # each group's break range: up to the 99.9th percentile of its observed quantities (within Q_CAP)
    grp_of_line = ug[unit_codes]
    q_hi = np.array([min(np.quantile(lines["quantity"].to_numpy()[grp_of_line == g], 0.999), Q_CAP - 1)
                     for g in range(len(groups))])
    net = MenuNet(len(cells), len(units), len(groups), torch.tensor(ug, device=DEVICE), a_init, q_hi, menu_type)
    hold = rng.random(len(lines)) < holdout_frac
    T = lambda x, dt=DTYPE: torch.tensor(x, dtype=dt, device=DEVICE)
    c_t, u_t, q_t, y_t = (T(cell_codes, torch.long), T(unit_codes, torch.long),
                          T(lines["quantity"].to_numpy().astype(float)), T(lnp))
    g_t = T(ug, torch.long)[u_t]
    tr, ho = T(~hold, torch.bool), T(hold, torch.bool)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    def nll(tau, mask):
        r = y_t[mask] - net.log_price(c_t[mask], u_t[mask], q_t[mask], tau)
        s = torch.exp(net.log_scale)[g_t[mask]]
        return (torch.log(s) + (NU + 1) / 2 * torch.log1p((r / s) ** 2 / NU)).mean()

    for step in range(steps):
        tau = tau_start * (tau_end / tau_start) ** (step / max(steps - 1, 1))
        d = net.steps()
        dbar = torch.zeros(len(groups), d.shape[1], dtype=DTYPE, device=DEVICE).index_add_(0, net.unit_group, d) \
            / torch.bincount(net.unit_group, minlength=len(groups)).clamp_min(1)[:, None]
        n_tr = float(tr.sum())
        loss = nll(tau, tr) + (l1 * d.sum() + shrink * ((d - dbar[net.unit_group]) ** 2).sum()) / n_tr
        opt.zero_grad(); loss.backward(); opt.step()
        if verbose and (step % 500 == 0 or step == steps - 1):
            with torch.no_grad():
                print(f"    [{menu_type}] step {step:5d} tau {tau:.3f} train {float(loss):.5f} held-out {float(nll(tau, ho)):.5f}",
                      flush=True)
    with torch.no_grad():
        held = float(nll(tau_end, ho))
    pbar = lines.groupby("product_id")["unit_price"].median()
    unit_group_of = pd.Series([groups[i] for i in ug], index=units)
    lm = LearnedMenu(net, tau_end, units, groups, unit_group_of, cells, pbar, {g: menu_type for g in groups})
    return lm, held


def fit_menu(lines: pd.DataFrame, **kw):
    """Fit both menu types; report held-out fit of each. Returns (best LearnedMenu, comparison table).
    The type is chosen for the whole dataset here (per-group choice is the next refinement)."""
    out = {}
    for mt in ("all_unit", "incremental"):
        out[mt] = fit_menu_net(lines, menu_type=mt, **kw)
    table = pd.DataFrame([dict(menu_type=mt, heldout_nll_per_line=h) for mt, (_, h) in out.items()])
    best = min(out, key=lambda k: out[k][1])
    lm = out[best][0]
    lm.loss_by_type = {k: v[1] for k, v in out.items()}
    return lm, table

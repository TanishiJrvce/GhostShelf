"""Stage 2 of the pilot: quantity choice against the frozen menu, with one price sensitivity.

Given that product j is bought in cell c (product x month x price list), the buyer chooses q:

    U_c(q) = f_g(q) - a * q * p_c(q) / pbar_j,        P_c(q) = exp U_c(q) / sum_q' exp U_c(q')

* options: every whole quantity 1..Q_max, plus one tail option for Q_max < q <= Q_top whose
  probability is the SUM of its members' probabilities. The tail sum is computed by
  quadrature over log-spaced nodes (the members are smooth there: one tier, smooth f).
* f_g: value of quantity for group g = category x price list. A restricted cubic spline in
  log q plus round-number and divisibility indicators, all chosen in advance (never inferred
  from where buyers bunch). No product intercept: it would cancel in P_c.
* a >= 0 is profiled on a grid that includes exactly 0. For fixed a the log-likelihood is
  concave in f's coefficients, so each profile point is a convex fit.

Because the pilot has no buyer types, every choice in a cell shares one utility vector,
so the likelihood is computed per cell from choice counts.
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .menu import StepMenu, tier_of

SPLINE_KNOTS = np.log([1, 4, 12, 40, 150])
ROUND_VALUES = [6, 10, 12, 24, 50, 100]
DIVISORS = [5, 6, 10, 12, 25, 100]
N_TAIL_NODES = 48
DEVICE = os.environ.get("MENUCHOICE_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
# Per-cell maths runs in float32 on the GPU (fast); per-cell log-likelihood terms are summed in
# float64, because float32 cannot resolve likelihood changes in a sum over ~10^6 choices.
DTYPE = torch.float32 if os.environ.get("MENUCHOICE_FP32") == "1" else torch.float64
torch.set_default_dtype(DTYPE)


def rcs_basis(x, knots=SPLINE_KNOTS):
    """Restricted cubic spline (linear beyond the outer knots) in x; returns len(knots)-1 columns."""
    x = np.asarray(x, dtype=float)
    k = knots
    pos3 = lambda v: np.clip(v, 0, None) ** 3
    cols = [x]
    for j in range(len(k) - 2):
        cols.append(pos3(x - k[j]) - pos3(x - k[-2]) * (k[-1] - k[j]) / (k[-1] - k[-2])
                    + pos3(x - k[-1]) * (k[-2] - k[j]) / (k[-1] - k[-2]))
    B = np.column_stack(cols)
    B[:, 1:] /= (k[-1] - k[0]) ** 2  # keep columns on a similar scale
    return B


@dataclass
class OptionGrid:
    q_max: int
    q_top: float
    q: np.ndarray        # integer options 1..q_max, then tail nodes
    log_w: np.ndarray    # 0 for integers; for tail nodes, log of each node's SHARE of the tail (sums to 1)
    is_tail: np.ndarray

    @classmethod
    def build(cls, q_max: int, q_top: float, n_nodes: int = N_TAIL_NODES):
        """The tail option stands for every whole quantity in (q_max, q_top]. Its member nodes carry
        quadrature weights normalised to sum to one, so that every option's value parameter means the
        same thing: the log-weight of that option as a whole. (With raw weights the tail's parameter
        would mean "value per member quantity", and the tail would start ~2,800 times too likely.)
        The normalising constant is a pure reparametrisation: it is absorbed by the tail's value."""
        ints = np.arange(1, q_max + 1, dtype=float)
        if q_top > q_max:
            u = np.linspace(np.log(q_max + 0.5), np.log(q_top + 0.5), n_nodes)
            du = np.diff(u)
            wu = np.zeros(n_nodes); wu[:-1] += du / 2; wu[1:] += du / 2   # trapezoid in log q
            nodes = np.exp(u)
            raw = np.log(wu * nodes)     # integral g(x)dx = integral g(e^u) e^u du
            log_w = raw - (np.log(np.exp(raw - raw.max()).sum()) + raw.max())
        else:
            nodes, log_w = np.zeros(0), np.zeros(0)
        q = np.concatenate([ints, nodes])
        return cls(q_max, q_top, q, np.concatenate([np.zeros(q_max), log_w]),
                   np.concatenate([np.zeros(q_max, bool), np.ones(len(nodes), bool)]))

    @property
    def n_options(self):  # integer options + one tail option
        return self.q_max + int(self.is_tail.any())

    def features(self):
        B = rcs_basis(np.log(self.q))
        qi = np.where(self.is_tail, -1, np.round(self.q)).astype(int)
        ind = [(qi == v).astype(float) for v in ROUND_VALUES]
        div = [((qi > 0) & (qi % m == 0)).astype(float) for m in DIVISORS]
        return np.column_stack([B] + ind + div)

    def option_index(self, quantity):
        """Column of the observed quantity: q-1 for q <= q_max, else the tail column."""
        quantity = np.asarray(quantity)
        return np.where(quantity <= self.q_max, quantity - 1, self.q_max).astype(int)


@dataclass
class CellData:
    """Everything Stage 2 needs, one row per cell."""
    cells: pd.DataFrame          # cell, product_id, category, price_list, group, a_c, n
    counts: np.ndarray           # cells x n_options choice counts
    rel_price: np.ndarray        # cells x len(grid.q): p_c(q) / pbar_j
    abs_price: np.ndarray        # cells x len(grid.q): p_c(q) in pounds
    grid: OptionGrid
    groups: list


def build_cells(lines: pd.DataFrame, menu: StepMenu, grid: OptionGrid, groups=None) -> CellData:
    """lines need cell, product_id, category, price_list, quantity, unit_price."""
    a_c = menu.cell_levels(lines)
    cols = ["product_id", "category", "price_list"] + (["pack_size"] if "pack_size" in lines else [])
    first = lines.groupby("cell", sort=False)[cols].first()
    cells = first.join(a_c.rename("a_c"))
    cells["n"] = lines.groupby("cell", sort=False).size()
    cells["group"] = cells["category"] + " | " + cells["price_list"]
    groups = groups or sorted(cells["group"].unique())
    cells = cells[cells["group"].isin(groups)].reset_index()
    pos = pd.Series(np.arange(len(cells)), index=cells["cell"])
    keep = lines["cell"].isin(pos.index)
    ci = pos.reindex(lines.loc[keep, "cell"]).to_numpy()
    oi = grid.option_index(lines.loc[keep, "quantity"].to_numpy())
    counts = np.zeros((len(cells), grid.n_options), dtype=np.float64)
    np.add.at(counts, (ci, oi), 1.0)
    delta = menu.delta_for(cells["product_id"].to_numpy(), cells["category"].to_numpy())
    k = tier_of(grid.q)
    log_p = cells["a_c"].to_numpy()[:, None] + delta[:, k]
    pbar = menu.pbar.reindex(cells["product_id"]).to_numpy()
    abs_price = np.exp(log_p)
    return CellData(cells, counts, abs_price / pbar[:, None], abs_price, grid, groups)


class ChoiceModel:
    """Stage 2 fit. For fixed a the penalised log-likelihood is concave in f's parameters.

    f_mode="free"   (pilot default): f_g(q) is a free value for every option and group, plus a
                    product-specific slope on log q. a is then identified only by how quantity
                    choices move with the menu ACROSS cells (month-to-month price changes, price
                    lists, step differences within a product), not by the shape of f.
    f_mode="spline": f_g is the restricted spline + fixed round-number/divisibility terms. Kept
                    as the restricted-f variant: it lets the tail shape of q decide a.
    """

    def __init__(self, data: CellData, f_mode: str = "free", product_slope: bool = True,
                 within: bool = False, ridge: float = 1.0):
        self.data, self.f_mode, self.ridge = data, f_mode, ridge
        g = data.grid
        self.log_w = torch.tensor(g.log_w, dtype=DTYPE, device=DEVICE)
        self.tail = torch.tensor(g.is_tail, device=DEVICE)
        self.q = torch.tensor(g.q, dtype=DTYPE, device=DEVICE)
        self.logq = torch.log(self.q)
        self.cost = torch.tensor(data.rel_price, dtype=DTYPE, device=DEVICE) * self.q  # C x O
        self.counts = torch.tensor(data.counts, dtype=DTYPE, device=DEVICE)
        self.n = self.counts.sum(1)
        self.N = float(self.n.sum())
        gi = pd.Categorical(data.cells["group"], categories=data.groups).codes
        self.gidx = torch.tensor(gi, dtype=torch.long, device=DEVICE)
        G = len(data.groups)
        if f_mode == "free":
            colmap = np.where(g.is_tail, g.q_max, np.round(g.q) - 1).astype(int)
            self.colmap = torch.tensor(colmap, dtype=torch.long, device=DEVICE)
            self.params = {"phi": torch.zeros(G, g.n_options, device=DEVICE)}
        else:
            self.X = torch.tensor(g.features(), dtype=DTYPE, device=DEVICE)
            self.params = {"theta": torch.zeros(G, self.X.shape[1], device=DEVICE)}
        # within=True (the pilot's design): every product x price list ("unit") gets its own slope
        # on log q and on q; the cost is split into the unit's average over months (cost_bar, with
        # its own coefficient a_between) and the deviation from it, which alone carries a. So a is
        # identified only by how choices move when that unit's menu changes between months.
        if product_slope or within:
            unit = data.cells["product_id"] + ("|" + data.cells["price_list"] if within else "")
            pcodes, self.units = pd.factorize(unit)
            self.pidx = torch.tensor(pcodes, dtype=torch.long, device=DEVICE)
            self.params["slope"] = torch.zeros(len(self.units), device=DEVICE)
            if within:
                self.params["lin"] = torch.zeros(len(self.units), device=DEVICE)
            # case size: where the data records bottles per case (Iowa), each unit gets its own weight on
            # "q is a whole number of cases". Buyers order whole cases whatever the price; the term is
            # constant over months, so it cannot stand in for a response to month-to-month price changes.
            pk = data.cells["pack_size"].to_numpy(float) if "pack_size" in data.cells else None
            if pk is not None and np.isfinite(pk).any():
                qi = np.where(g.is_tail, -1, np.round(g.q)).astype(int)
                pk = np.where(np.isfinite(pk) & (pk >= 2), pk, 0).astype(int)
                packX = (qi[None, :] > 0) & (pk[:, None] > 0) & (qi[None, :] % np.maximum(pk, 1)[:, None] == 0)
                self.packX = torch.tensor(packX, dtype=DTYPE, device=DEVICE)
                self.params["pack"] = torch.zeros(len(self.units), device=DEVICE)
        self.within = within
        if within:
            w = self.n[:, None]
            num = torch.zeros(len(self.units), self.cost.shape[1], device=DEVICE).index_add_(0, self.pidx, w * self.cost)
            den = torch.zeros(len(self.units), 1, device=DEVICE).index_add_(0, self.pidx, w)
            self.cost_bar = (num / den.clamp_min(1))[self.pidx]
            ug = torch.zeros(len(self.units), dtype=torch.long, device=DEVICE)
            ug[self.pidx] = self.gidx
            self.unit_group = ug
            self.params["a_between"] = torch.zeros((), device=DEVICE)

    def f_values(self, params):
        """C x O value of quantity (without the cost term)."""
        if self.f_mode == "free":
            F = params["phi"][:, self.colmap][self.gidx]
        else:
            F = (params["theta"] @ self.X.T)[self.gidx]
        if "slope" in params:
            F = F + params["slope"][self.pidx][:, None] * self.logq
        if "lin" in params:
            F = F - params["lin"][self.pidx][:, None] * (self.q / 100.0)
        if "pack" in params:
            F = F + params["pack"][self.pidx][:, None] * self.packX
        return F

    def utility(self, params, a, cost=None):
        """C x O utilities. With within=True: f - a_between*cost_bar - a*(cost - cost_bar)."""
        cost = self.cost if cost is None else cost
        U = self.f_values(params) - a * cost + self.log_w
        if self.within:
            U = U + (a - params["a_between"]) * self.cost_bar
        return U

    def option_logits(self, params, a, cost=None):
        """C x n_options log-utilities (tail = log of the summed member weights)."""
        U = self.utility(params, a, cost)
        if not bool(self.tail.any()):
            return U
        return torch.cat([U[:, ~self.tail], torch.logsumexp(U[:, self.tail], 1, keepdim=True)], 1)

    def loglik(self, params, a, cost=None):
        L = self.option_logits(params, a, cost)
        per_cell = (self.counts * L).sum(1) - self.n * torch.logsumexp(L, 1)
        return per_cell.double().sum()

    def penalised(self, params, a):
        pen = sum((v.double() ** 2).sum() for k, v in params.items() if k != "a_between")
        return float(self.loglik(params, a) - self.ridge * pen)

    @torch.no_grad()
    def fit_theta(self, a: float, max_sweeps: int = 2000, tol: float = 0.01, max_seconds: float = None,
                  trace_every: int = 0):
        """Maximise the penalised log-likelihood over f for fixed a. Returns the log-likelihood.

        Block-coordinate Newton (Fisher scoring), the same idea as the alternating projections
        the original study used for its fixed effects. Each sweep updates, in turn:
          * phi, one group at a time: an exact Newton step with that group's options x options matrix;
          * the unit terms (slope on log q, linear in q, and the case-size term where recorded): one small
            Newton step per unit, all units at once;
          * the cost-average coefficient a_between;
          * a re-centring step: a common shift of every unit slope in a group can be traded exactly
            for a log q shape in that group's phi, a flat direction that slows alternating updates;
            the shift is moved to wherever the ridge penalty is smallest.
        Every step is halved until the objective improves.

        Convergence. Along a near-flat direction the sweeps converge linearly: each gains a roughly
        constant fraction r of the one before, so "the last sweep gained < tol" can stop many units
        short (a far warm start stopped 5.4 units below the optimum). Two remedies, both standard:
          * extrapolation every EXTRAP_EVERY sweeps: move further along the parameters' path over those
            sweeps, P + beta (P - P_before) with beta doubled while the objective improves (the
            over-relaxation used to accelerate EM and alternating projections);
          * stopping on the estimated gain still to come, gain * r / (1 - r), with r the geometric
            mean ratio of recent sweep gains (Aitken's estimate), as well as on the last gain."""
        import time
        if self.f_mode != "free":
            raise NotImplementedError("the block-Newton solver supports f_mode='free' only")
        t0 = time.time()
        P_ = self.params
        obj = self.penalised(P_, a)
        unit_feats = [k for k in ("slope", "lin", "pack") if k in P_]
        X = {"slope": self.logq, "lin": -self.q / 100.0}
        if "pack" in P_:
            X["pack"] = self.packX
        n_opt = P_["phi"].shape[1]
        wq = torch.exp(self.log_w)
        opt_mean = lambda v: (torch.zeros(n_opt, device=DEVICE).index_add_(0, self.colmap, v * wq)
                              / torch.zeros(n_opt, device=DEVICE).index_add_(0, self.colmap, wq))
        # each unit feature's value per option: a common shift of that feature across a group's units is
        # matched exactly by the opposite shape in the group's free option values (flat in the likelihood)
        x_opt = {"slope": opt_mean(self.logq), "lin": opt_mean(-self.q / 100.0)}
        joint_ab = "a_between" in P_ and bool(unit_feats)     # a_between solved WITH the unit terms
        n = self.n
        sweeps = 0
        gains, remaining = [], np.inf
        snap = {k: v.clone() for k, v in P_.items()}
        for sweeps in range(1, max_sweeps + 1):
            start_obj = obj
            blocks = ["phi"] + (["unit"] + [f"recentre_{f}" for f in ("slope", "lin") if f in P_ and self.within]
                                if unit_feats else []) + (["a_between"] if "a_between" in P_ and not joint_ab else [])
            for block in blocks:
                if block.startswith("recentre_"):
                    # move the flat direction to where the ridge penalty is smallest (closed form):
                    # feature_u += c_g for units u in group g, phi_g -= c_g * x_opt
                    f = block[len("recentre_"):]
                    xo = x_opt[f]
                    G_ = P_["phi"].shape[0]
                    nu = torch.zeros(G_, device=DEVICE).index_add_(0, self.unit_group, torch.ones_like(P_[f]))
                    su = torch.zeros(G_, device=DEVICE).index_add_(0, self.unit_group, P_[f])
                    c = ((P_["phi"] * xo).sum(1) - su) / (nu + (xo ** 2).sum())
                    trial = dict(P_)
                    trial[f] = P_[f] + c[self.unit_group]
                    trial["phi"] = P_["phi"] - c[:, None] * xo
                    new_obj = self.penalised(trial, a)
                    if new_obj >= obj - 1e-9:
                        P_, obj = trial, new_obj
                    continue
                U = self.utility(P_, a)
                P = torch.softmax(U, 1)
                pi = torch.zeros(P.shape[0], P_["phi"].shape[1], device=DEVICE).index_add_(1, self.colmap, P)
                # observed counts spread over member quantities (matters only inside the tail option)
                W = self.counts[:, self.colmap] * P / pi[:, self.colmap].clamp_min(1e-300)
                R = W - n[:, None] * P
                step = {}
                if block == "phi":
                    G = torch.zeros_like(P_["phi"]).index_add_(0, self.gidx, self.counts - n[:, None] * pi)                         - 2 * self.ridge * P_["phi"]
                    D = torch.zeros_like(P_["phi"]).index_add_(0, self.gidx, n[:, None] * pi)
                    delta = torch.zeros_like(P_["phi"])
                    sq = torch.sqrt(n)[:, None] * pi
                    for g in range(P_["phi"].shape[0]):
                        rows = sq[self.gidx == g]
                        H = torch.diag(D[g] + 2 * self.ridge) - rows.T @ rows
                        delta[g] = torch.linalg.solve(H, G[g])
                    step["phi"] = delta
                elif block == "unit":
                    k = len(unit_feats)
                    m = [(P * X[f]).sum(1) for f in unit_feats]
                    g = torch.stack([torch.zeros(len(self.units), device=DEVICE).index_add_(0, self.pidx, (R * X[f]).sum(1))
                                     for f in unit_feats], 1) - 2 * self.ridge * torch.stack([P_[f] for f in unit_feats], 1)
                    H = torch.zeros(len(self.units), k, k, device=DEVICE)
                    for i, fi in enumerate(unit_feats):
                        for j, fj in enumerate(unit_feats):
                            cov = (P * X[fi] * X[fj]).sum(1) - m[i] * m[j]
                            H[:, i, j] = torch.zeros(len(self.units), device=DEVICE).index_add_(0, self.pidx, n * cov)
                    H = H + 2 * self.ridge * torch.eye(k, device=DEVICE)
                    if not joint_ab:
                        d = torch.linalg.solve(H, g.unsqueeze(-1)).squeeze(-1)
                    else:
                        # a_between with the unit terms in ONE exact Newton step. Its feature, -cost_bar, is
                        # close to q times the unit's average relative price, which the units' linear terms
                        # can almost reproduce: updated in separate blocks, the two zig-zag along that
                        # near-flat direction and the solver crawls. The joint Hessian is an arrowhead
                        # (block-diagonal over units plus one row/column for a_between), solved exactly
                        # by the Schur complement.
                        Xb = -self.cost_bar
                        mb = (P * Xb).sum(1)
                        hub = torch.stack([torch.zeros(len(self.units), device=DEVICE).index_add_(
                            0, self.pidx, n * ((P * X[f] * Xb).sum(1) - m[i] * mb)) for i, f in enumerate(unit_feats)], 1)
                        hbb = (n * ((P * Xb * Xb).sum(1) - mb ** 2)).sum()
                        gb = (R * Xb).sum()
                        Hg = torch.linalg.solve(H, g.unsqueeze(-1)).squeeze(-1)
                        Hh = torch.linalg.solve(H, hub.unsqueeze(-1)).squeeze(-1)
                        schur = (hbb - (hub * Hh).sum()).clamp_min(1e-12)
                        db = (gb - (hub * Hg).sum()) / schur
                        d = Hg - Hh * db
                        step["a_between"] = db
                    for i, f in enumerate(unit_feats):
                        step[f] = d[:, i]
                else:  # a_between: its feature is -cost_bar
                    Xb = -self.cost_bar
                    mb = (P * Xb).sum(1)
                    gb = (R * Xb).sum()
                    hb = (n * ((P * Xb * Xb).sum(1) - mb ** 2)).sum().clamp_min(1e-12)
                    step["a_between"] = gb / hb
                t = 1.0
                for _ in range(30):  # step halving until the objective improves
                    trial = dict(P_)
                    for kk, v in step.items():
                        trial[kk] = P_[kk] + t * v
                    new_obj = self.penalised(trial, a)
                    if new_obj >= obj - 1e-9:
                        P_, obj = trial, new_obj
                        break
                    t /= 2
            if sweeps % self.EXTRAP_EVERY == 0:
                d = {k: P_[k] - snap[k] for k in P_}
                beta, best = 1.0, (P_, obj)
                for _ in range(8):
                    trial = {k: P_[k] + beta * d[k] for k in P_}
                    new_obj = self.penalised(trial, a)
                    if new_obj <= best[1] + 1e-9:
                        break
                    best = (trial, new_obj)
                    beta *= 2
                P_, obj = best
                snap = {k: v.clone() for k, v in P_.items()}
            gain = obj - start_obj
            gains.append(max(gain, 0.0))
            if len(gains) >= 6 and min(gains[-6:-1]) > 0:
                r = float(np.exp(np.mean(np.log(np.array(gains[-5:]) + 1e-12) - np.log(np.array(gains[-6:-1]) + 1e-12))))
                remaining = gain * r / (1 - r) if r < 1 else np.inf
            if trace_every and sweeps % trace_every == 0:
                print(f"    sweep {sweeps:4d} {time.time() - t0:5.0f}s objective {obj:.3f} (last sweep +{gain:.3f}, "
                      f"estimated remaining {remaining:.3f})", flush=True)
            if gain < tol and (remaining < tol or gain < 1e-6):
                break
            if max_seconds and time.time() - t0 > max_seconds:
                break
        self.params = P_
        ok = gain < tol and (remaining < tol or gain < 1e-6)
        self.last_fit = type("Fit", (), dict(nit=sweeps, success=ok,
                                             message=f"{sweeps} sweeps, last sweep gained {gain:.4f}, "
                                                     f"estimated remaining {remaining:.4f}"))()
        return float(self.loglik(self.params, a))

    verbose = True
    EXTRAP_EVERY = 10

    def profile(self, a_grid):
        """Profile log-likelihood over a (warm-started from the previous grid point)."""
        import time
        out = []
        for a in a_grid:
            t = time.time()
            out.append(self.fit_theta(float(a)))
            if self.verbose:
                r = self.last_fit
                print(f"  profile a={a:<7g} ll={out[-1]:.2f} iters={r.nit} ok={r.success} {time.time() - t:.0f}s",
                      flush=True)
        return np.array(out)

    def estimate(self, a_grid, refine: bool = True):
        """MLE of a on [0, max grid] with the profile. Returns dict(a_hat, ll_hat, grid, ll)."""
        a_grid = np.asarray(a_grid, dtype=float)
        ll = self.profile(a_grid)
        # if the best value is the top of the grid, the peak lies beyond it: extend upwards until the
        # maximum is interior, so a_hat is never a grid edge reported as an estimate
        for _ in range(8):
            if int(np.argmax(ll)) < len(a_grid) - 1:
                break
            nxt = a_grid[-1] * 1.5 if a_grid[-1] > 0 else 0.01
            a_grid = np.append(a_grid, nxt)
            ll = np.append(ll, self.profile([nxt]))
        # Locate the peak between grid points by successive parabolic interpolation of the profile
        # (the profile log-likelihood is close to quadratic near its maximum). Each step fits a parabola
        # through the best point and its two neighbours, evaluates the profile at the vertex, and keeps
        # it if it is better. The curvature gives the profile's (uncalibrated) standard error.
        curvature = np.nan
        for _ in range(3 if refine else 0):
            o = np.argsort(a_grid); a_grid, ll = a_grid[o], ll[o]
            i = int(np.argmax(ll))
            if i == 0 or i == len(a_grid) - 1:
                break                                   # boundary maximum (e.g. a = 0): no interior vertex
            x, f = a_grid[i - 1:i + 2], ll[i - 1:i + 2]
            c2, c1, _ = np.polyfit(x, f, 2)
            if c2 >= 0:
                break
            curvature = 2 * c2
            v = float(np.clip(-c1 / (2 * c2), x[0], x[2]))
            if np.min(np.abs(a_grid - v)) < 1e-4 * max(abs(v), 1e-3):
                break                                   # already evaluated: converged
            a_grid = np.append(a_grid, v)
            ll = np.append(ll, self.profile([v]))
        o = np.argsort(a_grid); a_grid, ll = a_grid[o], ll[o]
        i = int(np.argmax(ll))
        a_hat, ll_hat = float(a_grid[i]), float(ll[i])
        self.fit_theta(a_hat)
        se = float(1 / np.sqrt(-curvature)) if np.isfinite(curvature) and curvature < 0 else np.nan
        return dict(a_hat=a_hat, ll_hat=ll_hat, grid=a_grid, ll=ll, se_profile_uncalibrated=se)

    def profile_interval(self, est, cutoff: float = 2.706):
        """{a : 2 (ll_hat - ll(a)) <= cutoff}, by linear interpolation on the profile grid.
        2.706 = 90% chi-square(1). NOT calibrated for correlated lines: the bootstrap is."""
        g = np.append(est["grid"], est["a_hat"]); ll = np.append(est["ll"], est["ll_hat"])
        o = np.argsort(g); g, ll = g[o], ll[o]
        dev = 2 * (est["ll_hat"] - ll) - cutoff
        idx = np.where(dev <= 0)[0]
        lo_i, hi_i = idx.min(), idx.max()
        cross = lambda i, j: g[i] + (g[j] - g[i]) * (-dev[i]) / (dev[j] - dev[i])
        lo = g[0] if lo_i == 0 else cross(lo_i - 1, lo_i)
        hi = g[-1] if hi_i == len(g) - 1 else cross(hi_i, hi_i + 1)
        return float(lo), float(hi)

    def probabilities(self, a, cost=None):
        """C x len(grid.q) member probabilities (tail nodes carry their quadrature mass)."""
        with torch.no_grad():
            return torch.softmax(self.utility(self.params, a, cost), 1)


def reprice(data: CellData, menu: StepMenu, a_c=None, flat_steps: bool = False) -> CellData:
    """A copy of `data` with different cell price levels and/or the steps removed.
    Used for placebo and identification-source checks; choice counts are unchanged."""
    cells = data.cells.copy()
    if a_c is not None:
        cells["a_c"] = np.asarray(a_c)
    delta = menu.delta_for(cells["product_id"].to_numpy(), cells["category"].to_numpy())
    if flat_steps:
        delta = np.zeros_like(delta)
    log_p = cells["a_c"].to_numpy()[:, None] + delta[:, tier_of(data.grid.q)]
    pbar = menu.pbar.reindex(cells["product_id"]).to_numpy()
    abs_price = np.exp(log_p)
    return CellData(cells, data.counts, abs_price / pbar[:, None], abs_price, data.grid, data.groups)


def cell_data_from_prices(lines: pd.DataFrame, cells: pd.DataFrame, abs_price: np.ndarray, pbar: np.ndarray,
                          ok: np.ndarray, grid: OptionGrid) -> CellData:
    """CellData for the exact solver from ANY menu's prices (fixed tiers or the menu network).
    cells: one row per cell with cell, product_id, category, price_list, a_c (aligned with abs_price);
    only cells with a complete menu (ok) and at least one purchase in `lines` are kept."""
    n = lines.groupby("cell").size()
    use = ok & cells["cell"].map(n).fillna(0).to_numpy().astype(bool)
    c = cells[use].reset_index(drop=True).copy()
    c["n"] = c["cell"].map(n).to_numpy()
    c["group"] = c["category"] + " | " + c["price_list"]
    pos = pd.Series(np.arange(len(c)), index=c["cell"])
    keep = lines["cell"].isin(pos.index)
    counts = np.zeros((len(c), grid.n_options))
    np.add.at(counts, (pos.reindex(lines.loc[keep, "cell"]).to_numpy(),
                       grid.option_index(lines.loc[keep, "quantity"].to_numpy())), 1.0)
    ap = abs_price[use]
    return CellData(c, counts, ap / pbar[use][:, None], ap, grid, sorted(c["group"].unique()))

"""MenuChoice Stage 2, full version: buyer-type encoder + quantity-choice head with buyer-specific
price sensitivity.

For purchase i of product j by buyer b, in cell c (product x month x price list), unit u = (j, l):

    z_i      = encoder(earlier invoices of buyer b)            (GRU; guests get a learned guest vector)
    alpha_i  = softplus(MLP(z_i, group))                        (price sensitivity, per buyer type)
    U_i(q)   = phi_g(q) + slope_u log q - lin_u q/100           (value of quantity, as in the pilot)
             + pref(z_i, group) . B(log q)                      (buyer type shifts quantity preference)
             - alpha_i (cost_c(q) - cost_bar_u(q)) - a_between cost_bar_u(q)
    P_i(q)   = softmax over every whole quantity up to q_max, plus a summed tail option

Within design as in the pilot: alpha only multiplies the month-to-month deviation of the unit's
menu cost, so it is identified by how choices move when that product's menu changes.
The encoder sees ONLY invoices dated strictly before the purchase (the original study's rule).
Trained per purchase with Adam on the GPU; switches turn each component off for the ablations.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .choice import DEVICE, OptionGrid, rcs_basis

T32 = torch.float32  # neural training runs in float32
INV_FEATURES = ["log_gap_days", "n_lines", "mean_log_q", "t1", "t2_5", "t6_11", "t12_23", "t24_99", "t100", "log_spend"]


# ----------------------------------------------------------------------------- data
def invoice_table(purchases: pd.DataFrame) -> pd.DataFrame:
    """One row per invoice of a registered buyer, with the summary features the encoder reads."""
    p = purchases[purchases["buyer_id"].notna()]
    q = p["quantity"]
    tiers = pd.cut(q, [0, 1, 5, 11, 23, 99, np.inf], labels=["t1", "t2_5", "t6_11", "t12_23", "t24_99", "t100"])
    inv = p.assign(log_q=np.log(q), tier=tiers).groupby("invoice_id").agg(
        buyer_id=("buyer_id", "first"), date=("date", "min"), n_lines=("quantity", "size"),
        mean_log_q=("log_q", "mean"), spend=("spend", "sum"), units=("quantity", "sum"))
    shares = pd.crosstab(p["invoice_id"], tiers, normalize="index").reindex(columns=INV_FEATURES[3:9], fill_value=0)
    inv = inv.join(shares).sort_values(["buyer_id", "date"]).reset_index()
    inv["log_gap_days"] = np.log1p(inv.groupby("buyer_id")["date"].diff().dt.total_seconds().fillna(0) / 86400)
    inv["lines_raw"] = inv["n_lines"]                         # exact counts, kept for the buyer segments
    inv["n_lines"] = np.log1p(inv["n_lines"])
    inv["log_spend"] = np.log1p(inv["spend"])
    inv["pos"] = inv.groupby("buyer_id").cumcount()          # 0 = the buyer's first invoice
    return inv


@dataclass
class Batchable:
    """Tensors for every purchase plus the padded invoice sequences of every registered buyer."""
    cell: torch.Tensor; unit: torch.Tensor; group: torch.Tensor; opt: torch.Tensor   # per purchase
    buyer: torch.Tensor; pos: torch.Tensor                                              # -1 buyer = guest
    seq: torch.Tensor; seq_len: torch.Tensor                                            # buyers x L x F
    n: int


def make_batchable(purchases, grid: OptionGrid, cell_index, unit_index, groups, inv: pd.DataFrame,
                   feat_mean=None, feat_std=None):
    X = inv[INV_FEATURES].to_numpy(float)
    if feat_mean is None:
        feat_mean, feat_std = X.mean(0), X.std(0) + 1e-6
    X = (X - feat_mean) / feat_std
    bcodes, buyers = pd.factorize(inv["buyer_id"])
    L = int(inv["pos"].max()) + 1
    seq = np.zeros((len(buyers), L, len(INV_FEATURES)), dtype=np.float32)
    seq[bcodes, inv["pos"].to_numpy()] = X
    seq_len = np.bincount(bcodes, minlength=len(buyers))
    inv_pos = pd.Series(inv["pos"].to_numpy(), index=inv["invoice_id"])
    inv_buyer = pd.Series(bcodes, index=inv["invoice_id"])
    reg = purchases["buyer_id"].notna().to_numpy()
    buyer = np.full(len(purchases), -1)
    pos = np.zeros(len(purchases), dtype=int)
    buyer[reg] = inv_buyer.reindex(purchases.loc[reg, "invoice_id"]).to_numpy()
    pos[reg] = inv_pos.reindex(purchases.loc[reg, "invoice_id"]).to_numpy()
    grp = (purchases["category"] + " | " + purchases["price_list"]).map({g: i for i, g in enumerate(groups)})
    t = lambda x, dt=torch.long: torch.tensor(np.asarray(x), dtype=dt, device=DEVICE)
    b = Batchable(cell=t(cell_index), unit=t(unit_index), group=t(grp.to_numpy()),
                  opt=t(grid.option_index(purchases["quantity"].to_numpy())), buyer=t(buyer), pos=t(pos),
                  seq=t(seq, T32), seq_len=t(seq_len), n=len(purchases))
    return b, feat_mean, feat_std


# ----------------------------------------------------------------------------- model
class ChoiceNet(torch.nn.Module):
    def __init__(self, grid: OptionGrid, cost, cost_bar_unit, n_units, n_groups, phi_init,
                 use_buyer=True, het_alpha=True, hidden=32, zdim=8, gdim=4):
        super().__init__()
        self.use_buyer, self.het_alpha = use_buyer, het_alpha
        g = grid
        self.q = torch.tensor(g.q, dtype=T32, device=DEVICE)
        self.logq = torch.log(self.q)
        self.log_w = torch.tensor(g.log_w, dtype=T32, device=DEVICE)
        self.tail = torch.tensor(g.is_tail, device=DEVICE)
        self.colmap = torch.tensor(np.where(g.is_tail, g.q_max, np.round(g.q) - 1).astype(int), device=DEVICE)
        self.B = torch.tensor(rcs_basis(np.log(g.q)), dtype=T32, device=DEVICE)          # O x 4
        self.cost = cost                    # cells x O  (float32, on device)
        self.cost_bar = cost_bar_unit       # units x O
        self.phi = torch.nn.Parameter(torch.tensor(phi_init, dtype=T32, device=DEVICE))
        self.slope = torch.nn.Parameter(torch.zeros(n_units, device=DEVICE))
        self.lin = torch.nn.Parameter(torch.zeros(n_units, device=DEVICE))
        self.a_between = torch.nn.Parameter(torch.zeros((), device=DEVICE))
        self.gemb = torch.nn.Embedding(n_groups, gdim).to(DEVICE)
        if use_buyer:
            self.gru = torch.nn.GRU(len(INV_FEATURES), hidden, batch_first=True).to(DEVICE)
            self.h_new = torch.nn.Parameter(torch.zeros(hidden, device=DEVICE))   # buyer with no history
            self.h_guest = torch.nn.Parameter(torch.zeros(hidden, device=DEVICE))
            self.to_z = torch.nn.Linear(hidden + 1, zdim).to(DEVICE)
            self.pref = torch.nn.Linear(zdim + gdim, self.B.shape[1]).to(DEVICE)
            torch.nn.init.zeros_(self.pref.weight); torch.nn.init.zeros_(self.pref.bias)
        in_a = (zdim if use_buyer else 0) + gdim
        if het_alpha:
            self.alpha_mlp = torch.nn.Sequential(torch.nn.Linear(in_a, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)).to(DEVICE)
            torch.nn.init.zeros_(self.alpha_mlp[2].weight)
            torch.nn.init.constant_(self.alpha_mlp[2].bias, float(np.log(np.expm1(0.03))))
        else:
            self.alpha_raw = torch.nn.Parameter(torch.tensor(float(np.log(np.expm1(0.03))), device=DEVICE))
        self.float()   # the neural model trains in float32 (the pilot's solver sets float64 as default)

    def purchase_states(self, data: Batchable, idx):
        """GRU state of each purchase's buyer BEFORE the purchase's invoice (causal), for this batch only.
        Runs the GRU over just the buyers in the batch and only as far as the latest invoice needed
        (packed, so short histories cost nothing): the memory of a step scales with the batch, not with
        the longest history in the data (one buyer has 373 invoices; the median buyer has 3)."""
        b, pos = data.buyer[idx], data.pos[idx]
        reg = b >= 0
        h = self.h_guest.expand(len(idx), -1).clone()
        if not reg.any():
            return h, pos, reg
        ub, inv = torch.unique(b[reg], return_inverse=True)
        need = torch.zeros(len(ub), dtype=pos.dtype, device=pos.device).scatter_reduce(
            0, inv, pos[reg], reduce="amax", include_self=True)           # invoices before the latest one used
        L = int(need.max())
        states = self.h_new.expand(len(ub), 1, -1)
        if L > 0:
            has = need > 0
            packed = torch.nn.utils.rnn.pack_padded_sequence(
                data.seq[ub[has], :L], need[has].cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            out, _ = torch.nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=L)
            full = out.new_zeros(len(ub), L, out.shape[2])
            full[has] = out
            states = torch.cat([states, full], 1)                         # index k = state before invoice k
        h[reg] = states[inv, pos[reg]]
        return h, pos, reg

    def components(self, data: Batchable, idx, states=None):
        g = data.group[idx]
        ge = self.gemb(g)
        if self.use_buyer:
            h, pos, reg = self.purchase_states(data, idx)
            npri = torch.log1p(pos.to(T32)) * reg.to(T32)
            z = torch.tanh(self.to_z(torch.cat([h, npri[:, None]], 1)))
            feats = torch.cat([z, ge], 1)
        else:
            z, feats = None, ge
        alpha = F.softplus(self.alpha_mlp(feats)).squeeze(1) if self.het_alpha else F.softplus(self.alpha_raw).expand(len(idx))
        return g, z, feats, alpha

    def utility(self, data: Batchable, idx, states=None, cost_override=None):
        g, z, feats, alpha = self.components(data, idx, states)
        u, c = data.unit[idx], data.cell[idx]
        Fv = self.phi[g][:, self.colmap] + self.slope[u][:, None] * self.logq - self.lin[u][:, None] * self.q / 100
        if self.use_buyer:
            Fv = Fv + self.pref(feats) @ self.B.T
        cost = self.cost[c] if cost_override is None else cost_override
        cb = self.cost_bar[u]
        return Fv - alpha[:, None] * (cost - cb) - self.a_between * cb + self.log_w, alpha

    def option_logits(self, U):
        return torch.cat([U[:, ~self.tail], torch.logsumexp(U[:, self.tail], 1, keepdim=True)], 1)

    def nll(self, data, idx, states=None):
        U, _ = self.utility(data, idx, states)
        L = self.option_logits(U)
        return -(L.gather(1, data.opt[idx][:, None]).squeeze(1) - torch.logsumexp(L, 1))


FIXED_EFFECTS = ("phi", "slope", "lin", "a_between")   # estimated exactly by the block-Newton solver


@torch.no_grad()
def init_from_exact(net: ChoiceNet, cm, alpha: float, groups: list, units: pd.Index):
    """Copy the exact (block-Newton) estimates of the model without buyer types into the network:
    value of each quantity option per group, each product x price list's slope and linear term, the
    cost-average coefficient, and alpha. Matched by group and unit NAME, so index orders may differ."""
    pg = cm.params["phi"].to(T32)
    gpos = {g: i for i, g in enumerate(cm.data.groups)}
    for i, g in enumerate(groups):
        if g in gpos:
            net.phi[i] = pg[gpos[g]].to(net.phi.device)
    upos = pd.Series(np.arange(len(cm.units)), index=cm.units).reindex(units).to_numpy()
    found = ~np.isnan(upos)
    dst = torch.tensor(np.where(found)[0], device=net.slope.device)
    src = torch.tensor(upos[found].astype(int), device=net.slope.device)
    for k in ("slope", "lin"):
        getattr(net, k)[dst] = cm.params[k].to(T32)[src]
    net.a_between.copy_(cm.params["a_between"].to(T32))
    raw = float(np.log(np.expm1(max(alpha, 1e-6))))
    if net.het_alpha:
        net.alpha_mlp[2].bias.fill_(raw)
    else:
        net.alpha_raw.fill_(raw)


def train(model: ChoiceNet, data: Batchable, epochs=8, batch=8192, lr=0.01, seed=0, verbose=True,
          val: "Batchable" = None, freeze_fixed_effects=True):
    """Train the buyer-type layer with Adam (cosine learning-rate decay).
    * The fixed effects (per-option values, per-product terms) are estimated EXACTLY beforehand by the
      block-Newton solver (init_from_exact) and frozen here: they are thousands of parameters, many with
      little data, which is what exact solvers are for and what Adam's per-parameter scaling handles badly.
      Adam learns only what is new: the encoder, the buyer-specific quantity preference and alpha.
    * With `val`, the best state among the starting point (epoch 0) and every epoch is kept, so the
      result can never be worse on validation than the exact model without buyer types."""
    import copy
    for n, p in model.named_parameters():
        p.requires_grad_(not (freeze_fixed_effects and n in FIXED_EFFECTS))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    steps_per_epoch = (data.n + batch - 1) // batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    best, best_state = -np.inf, None
    if val is not None:
        best, _ = evaluate(model, val)
        best_state = copy.deepcopy(model.state_dict())
        if verbose:
            print(f"    epoch 0: validation ll {best:.4f} (starting point)", flush=True)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(data.n, generator=gen).to(DEVICE)
        tot = 0.0
        for s in range(0, data.n, batch):
            idx = perm[s:s + batch]
            states = None   # buyer states are computed per batch inside the model
            loss = model.nll(data, idx, states).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {ep + 1}; stopping instead of training on NaN")
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss) * len(idx)
        msg = f"    epoch {ep + 1}/{epochs}: train nll {tot / data.n:.4f}"
        if val is not None:
            v, _ = evaluate(model, val)
            msg += f" | validation ll {v:.4f}"
            if v > best:
                best, best_state = v, copy.deepcopy(model.state_dict())
        if verbose:
            print(msg, flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


@torch.no_grad()
def evaluate(model: ChoiceNet, data: Batchable, batch=16384):
    """Mean log-likelihood per purchase and per-purchase alpha."""
    states = None   # buyer states are computed per batch inside the model
    ll, alphas = [], []
    for s in range(0, data.n, batch):
        idx = torch.arange(s, min(s + batch, data.n), device=DEVICE)
        ll.append(-model.nll(data, idx, states))
        alphas.append(model.components(data, idx, states)[3])
    return float(torch.cat(ll).mean()), torch.cat(alphas).cpu().numpy()


@torch.no_grad()
def flatten(model: ChoiceNet, data: Batchable, abs_price, batch=16384, subset=None):
    """Baseline-expenditure-preserving menu flattening, per purchase, with each buyer's own alpha.
    abs_price: cells x O unit prices in pounds (tensor). Returns purchase-averaged effects."""
    states = None   # buyer states are computed per batch inside the model
    q = model.q
    acc = dict(q0=0.0, q1=0.0, s0=0.0, s1=0.0, lq0=0.0, lq1=0.0)
    all_idx = torch.arange(data.n, device=DEVICE) if subset is None else subset
    for s in range(0, len(all_idx), batch):
        idx = all_idx[s:s + batch]
        U0, alpha = model.utility(data, idx, states)
        P0 = torch.softmax(U0, 1)
        p = abs_price[data.cell[idx]]
        cflat = (P0 * q * p).sum(1) / (P0 * q).sum(1)                       # baseline quantity-weighted price
        rel_scale = model.cost[data.cell[idx]][:, :1] / (q[0] * p[:, :1])   # cost = q * p / pbar
        U1, _ = model.utility(data, idx, states, cost_override=(cflat[:, None] * q) * rel_scale)
        P1 = torch.softmax(U1, 1)
        acc["q0"] += float((P0 * q).sum()); acc["q1"] += float((P1 * q).sum())
        acc["s0"] += float((P0 * q * p).sum()); acc["s1"] += float((P1 * q * cflat[:, None]).sum())
        acc["lq0"] += float((P0 * model.logq).sum()); acc["lq1"] += float((P1 * model.logq).sum())
    n = len(all_idx)
    return {"purchases": n, "baseline E[q]": acc["q0"] / n, "flat E[q]": acc["q1"] / n,
            "change E[q] %": 100 * (acc["q1"] / acc["q0"] - 1),
            "change E[spend] %": 100 * (acc["s1"] / acc["s0"] - 1),
            "change E[log q]": (acc["lq1"] - acc["lq0"]) / n}


@torch.no_grad()
def simulate_quantities(model: ChoiceNet, data: Batchable, grid: OptionGrid, seed=0, batch=16384):
    """Draw one quantity per purchase from the fitted model (known truth for the showcase).
    A draw in the tail option becomes a whole quantity above q_max, drawn from the tail's members."""
    gen = torch.Generator(device=DEVICE).manual_seed(seed)
    states = None   # buyer states are computed per batch inside the model
    out = []
    for s in range(0, data.n, batch):
        idx = torch.arange(s, min(s + batch, data.n), device=DEVICE)
        U, _ = model.utility(data, idx, states)
        draw = torch.multinomial(torch.softmax(U.double(), 1), 1, generator=gen).squeeze(1)
        out.append(draw)
    q = grid.q[torch.cat(out).cpu().numpy()]
    tail = q > grid.q_max
    q[tail] = np.clip(np.round(q[tail]), grid.q_max + 1, grid.q_top)
    return np.round(q).astype(float)

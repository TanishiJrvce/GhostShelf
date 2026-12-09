"""Whole-trip features expressed in the known decision-energy coordinates.

The actor sees independent reorder urgency and complete menu tokens directly,
so it need not relearn the single-product DP just to coordinate products. A
learned loading calibrates approximate successor-value features instead of
treating an unvalidated critic as an exact continuation-cost component.
"""
import phase4_runtime
import torch
from torch import nn
from phase4_basket import BasketFeatures, local_economics as legacy_local, safe_logsumexp
from phase4_menu_economics import local_economics as complete_local
from phase4_single import normalize_context
from phase4_joint_value import baseline_at
from phase4_sigma_actor import SigmaTripPolicy, direct_future
from phase4_value_actor import continuation_features


def local_economics(w, stock, price):
    return complete_local(w, stock, price) if 'cash' in w else legacy_local(w, stock, price)


def menu_cash(w):
    if 'cash' in w:
        return w['cash'].double(), w['action_valid_by_regime']
    c = w['context'].double(); q = w['quantities'].double()
    cash = torch.where(c[:, :, 29, None] > .5, q*(1-c[:, :, 9, None]*(q >= c[:, :, 8, None])), q)
    cash = torch.where(c[:, :, 30, None] > .5, q-c[:, :, 9, None]*torch.clamp(q-c[:, :, 8, None], min=0), cash)
    pack = (w['pack_counts'].double()*torch.stack((c[:, :, 12], c[:, :, 14]), -1)[:, :, None]).sum(-1)
    cash = torch.where(c[:, :, 31, None] > .5, pack, cash)
    prices = c[:, :, 15:18]*w['money'].double()[:, :, None]
    return cash[:, :, None]*prices[:, :, :, None], w['action_valid'][:, :, None].expand(-1, -1, 3, -1)


class EnergyFeatures(BasketFeatures):
    def __init__(self, width=64):
        super().__init__(width)
        self.menu_encoder = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh())
        self.item[0] = nn.Linear(101, width)
        self.global_net[0] = nn.Linear(3*width+8, width)

    def forward(self, w, stock, price, owner=None):
        if owner is not None: w = {key: value[owner] for key, value in w.items()}
        c = w['context']; b, j, _ = c.shape
        normalized = normalize_context(c.reshape(-1, 32)).reshape(b, j, 32)
        coverage = stock/c[:, :, 4]
        state = torch.stack((stock/c[:, :, 5], coverage/(1+coverage), torch.sin(2*torch.pi*coverage), torch.cos(2*torch.pi*coverage)), -1)
        regime = torch.nn.functional.one_hot(price, 3).float()[:, None].expand(b, j, 3)
        money = w['money']; mean_money = money.mean(-1); sigma = w['sigma'].double()
        local = local_economics(w, stock, price)
        logs = torch.log_softmax((-local['base_q']/sigma[:, None, None]).masked_fill(~local['feasible'], -torch.inf), -1)
        p = logs.exp(); positive = logs[:, :, 1:].masked_fill(~local['feasible'][:, :, 1:], -torch.inf)
        order_possible = local['feasible'][:, :, 1:].any(-1)
        order_odds = safe_logsumexp(positive, -1)-logs[:, :, 0]
        order_odds = torch.where(order_possible, order_odds, torch.zeros_like(order_odds))
        current_price = torch.gather(c[:, :, 15:18], 2, price[:, None, None].expand(b, j, 1))[:, :, 0]*money
        bias, _ = baseline_at(w, stock, price)
        entropy = -(p*torch.where(torch.isfinite(logs), logs, 0)).sum(-1)
        energy = torch.stack((torch.asinh(current_price.double()/sigma[:, None]),
            torch.asinh(c[:, :, 1].double()*money/sigma[:, None]),
            torch.asinh(c[:, :, 2].double()*current_price/sigma[:, None]),
            torch.asinh(c[:, :, 3].double()*money/sigma[:, None]),
            torch.log1p(w['shared'].double()/sigma)[:, None].expand(b, j), torch.asinh(order_odds),
            (p*local['quantities']).sum(-1)/c[:, :, 5], 1-p[:, :, 0], entropy/(1+entropy),
            torch.asinh(bias*money/sigma[:, None]), order_possible.double(),
            (p*local['after']).sum(-1)/c[:, :, 5]), -1).float()
        cash, valid = menu_cash(w); quantity = w['quantities']/c[:, :, 5, None]
        tokens = torch.cat((quantity[:, :, :, None], torch.log1p(cash/(sigma[:, None, None, None]*c[:, :, 5, None, None])).permute(0, 1, 3, 2).float(),
                            valid.permute(0, 1, 3, 2).float()), -1)
        encoded_menu = self.menu_encoder(tokens)
        mask = valid.any(2); count = mask.sum(-1).clamp(min=1)
        menu_mean = (encoded_menu*mask[:, :, :, None]).sum(2)/count[:, :, None]
        menu_min = encoded_menu.masked_fill(~mask[:, :, :, None], torch.inf).min(2).values
        menu_max = encoded_menu.masked_fill(~mask[:, :, :, None], -torch.inf).max(2).values
        menu = torch.cat((menu_mean, menu_min, menu_max, torch.log1p(count.float())[:, :, None]), -1)
        item = self.item(torch.cat((normalized, state, regime, (money/mean_money[:, None])[:, :, None], energy, menu), -1))
        # The independent-product joint visit log odds are computed from its
        # known partition, including extremely unlikely but feasible visits.
        relative = logs-logs[:, :, :1]
        z = torch.logsumexp(relative, -1)
        pos = safe_logsumexp(relative[:, :, 1:].masked_fill(~local['feasible'][:, :, 1:], -torch.inf), -1)
        suffix = torch.flip(torch.cumsum(torch.flip(z, (-1,)), -1), (-1,))-z
        joint_odds = safe_logsumexp(pos+suffix, -1)
        joint_odds = torch.where(torch.isfinite(joint_odds), joint_odds, torch.zeros_like(joint_odds))
        common = torch.stack((w['shared']/mean_money, torch.log(w['sigma']/mean_money),
            torch.full_like(mean_money, j/24), coverage.min(-1).values/(1+coverage.min(-1).values),
            stock.sum(-1)/c[:, :, 5].sum(-1), torch.log1p(w['shared'].double()/sigma).float(),
            torch.asinh(joint_odds).float(), (1-p[:, :, 0]).max(-1).values.float()), -1)
        pooled = torch.cat((item.mean(1), item.min(1).values, item.max(1).values, common), -1)
        return item, self.global_net(pooled)


class EnergyTripPolicy(SigmaTripPolicy):
    version = 'energy_actor_v1'

    def __init__(self, width=64, plans=4):
        super().__init__(width, plans); self.features = EnergyFeatures(width)
        self.future_loading = nn.Linear(width, plans)
        nn.init.zeros_(self.future_loading.weight); nn.init.zeros_(self.future_loading.bias)

    def distribution(self, w, stock, price, critic=None, table=None, future=None):
        local = local_economics(w, stock, price)
        item, global_state = self.features(w, stock, price)
        _, zero_global = self.features({**w, 'shared': torch.zeros_like(w['shared'])}, stock, price)
        b, j, a = local['quantities'].shape
        if future is None:
            if 'cash' in w: raise ValueError('Supply the explicitly trained full-menu continuation-feature mode.')
            if critic is None: raise ValueError('Supply the frozen critic or its future features.')
            future = continuation_features(critic, w, stock, price, local, table) if table is not None else direct_future(critic, w, stock, price, local)
        sigma = w['sigma'].double()
        normalized = (future/sigma[:, None, None, None]).permute(0, 2, 3, 1).float()
        cap = w['context'][:, :, 5]; usage = w['context'][:, :, 4]
        physical = torch.stack((local['quantities']/cap[:, :, None], local['after']/cap[:, :, None], local['short']/usage[:, :, None]), -1).float()
        def scores(global_features, future_features):
            inputs = torch.cat((item[:, :, None].expand(b, j, a, -1), global_features[:, None, None].expand(b, j, a, -1), physical, future_features), -1)
            return self.action(inputs).permute(0, 3, 1, 2).double()
        residual = scores(global_state, normalized)-scores(zero_global, torch.zeros_like(normalized))
        loading = 1+self.future_loading(global_state).double()
        logits = -local['base_q'][:, None]/sigma[:, None, None, None]
        logits = logits-w['beta'].double()[:, None, None, None]*future*loading[:, :, None, None]/sigma[:, None, None, None]+residual
        logits = logits.masked_fill(~local['feasible'][:, None], -torch.inf)
        logits = logits-torch.logsumexp(logits, -1, keepdim=True)
        zero = logits[:, :, :, 0]
        weights = torch.log_softmax(self.mixture(global_state).double(), -1)+zero.sum(-1)
        weights = weights-torch.logsumexp(weights, -1, keepdim=True); logits = logits-zero[:, :, :, None]
        z = torch.logsumexp(logits, -1); positive = safe_logsumexp(logits[:, :, :, 1:], -1)
        suffix = torch.flip(torch.cumsum(torch.flip(z, (-1,)), -1), (-1,))-z
        first = positive+suffix; nonempty = safe_logsumexp(first, -1)
        trip_adjust = (self.trip(global_state)-self.trip(zero_global)).double()[:, 0]
        charge = -w['shared'].double()/sigma+trip_adjust
        score = safe_logsumexp(weights+nonempty, -1)+charge
        return dict(logits=logits, logweights=weights, first=first, nonempty=nonempty, nonempty_score=score,
            logz=torch.nn.functional.softplus(score), charge=charge, local=local)


def upgrade_state(actor, saved):
    result = actor.state_dict()
    extensible = {'features.item.0.weight', 'features.global_net.0.weight'}
    for name, value in saved.items():
        if name not in result: raise RuntimeError('Unknown actor checkpoint parameter: '+name)
        if value.shape == result[name].shape: result[name] = value
        elif name in extensible and value.shape[0] == result[name].shape[0] and value.shape[1] < result[name].shape[1]:
            expanded = torch.zeros_like(result[name]); expanded[:, :value.shape[1]] = value; result[name] = expanded
        else: raise RuntimeError('Unaccounted actor shape change: '+name)
    missing = set(result)-set(saved)
    if any(not (name.startswith('features.menu_encoder.') or name.startswith('future_loading.')) for name in missing):
        raise RuntimeError('An actor checkpoint parameter is missing.')
    return result

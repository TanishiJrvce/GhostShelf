"""Shared-cost continuation effects learned directly in decision-noise units.

V(x,p) = sum_j V0_j(x_j,p) + sigma * g(x,p,K).
The learned heads have no K/sigma or discount-horizon output multiplier.
Zero-K subtraction enforces independent-product additivity continuously at K=0.
Price-specific zero-stock anchoring removes choice-irrelevant constants.
"""
import phase4_runtime
import torch
from phase4_joint_value import JointValue, baseline_at
from phase4_single import normalize_context
from phase4_basket import local_economics, take_world


def features(world, stock, price):
    c = world['context']; b, j = stock.shape
    if bool(torch.any(c[:, :, 0] != 0)):
        raise ValueError('Sigma critic requires independent K=0 baseline contexts.')
    money = world['money']; mean_money = money.mean(-1)
    value, slope = baseline_at(world, stock, price)
    coverage = stock / c[:, :, 4]
    state = torch.stack((stock/c[:, :, 5], coverage/(1+coverage),
        torch.relu(c[:, :, 4]-stock)/c[:, :, 4], torch.sin(2*torch.pi*coverage),
        torch.cos(2*torch.pi*coverage), value.float()/c[:, :, 5], slope.float()), -1)
    normalized = normalize_context(c.reshape(-1, 32)).reshape(b, j, 32)
    regime = torch.nn.functional.one_hot(price, 3).float()[:, None].expand(b, j, 3)
    monetary = torch.stack((money/mean_money[:, None], world['shared'][:, None]/money,
                            world['sigma'][:, None]/money), -1)
    local = local_economics(world, stock, price)
    logits = (-local['base_q']/world['sigma'].double()[:, None, None]).masked_fill(~local['feasible'], -torch.inf)
    logs = torch.log_softmax(logits, -1); solo = logs.exp()
    order = 1-solo[:, :, 0]
    quantity = (solo*local['quantities']).sum(-1)/c[:, :, 5]
    entropy = -(solo*torch.where(torch.isfinite(logs), logs, torch.zeros_like(logs))).sum(-1)
    bias, _ = baseline_at({**world, 'base_values': world['base_trips']}, stock, price)
    row = torch.arange(b, device=stock.device)[:, None]
    item = torch.arange(j, device=stock.device)[None]
    origin = world['base_trips'][row, item, price[:, None], 0]
    # These are bounded frequency INPUTS. No learned output is multiplied by
    # the discounted horizon; the original unbounded count feature is removed.
    frequency = (bias+origin)*(1-world['beta'].double()[:, None])
    origin_frequency = origin*(1-world['beta'].double()[:, None])
    forecast = torch.stack((order, quantity, entropy/(1+entropy), frequency, origin_frequency), -1).float()
    common = torch.stack((world['shared']/mean_money, torch.log(world['sigma']/mean_money),
        torch.full_like(mean_money, j/24), coverage.min(-1).values/(1+coverage.min(-1).values),
        stock.sum(-1)/c[:, :, 5].sum(-1)), -1)
    common = torch.cat((common, (1-solo[:, :, 0].prod(-1))[:, None].float(), order.mean(-1)[:, None].float()), -1)
    phase = torch.stack((torch.sin(2*torch.pi*stock.double()), torch.cos(2*torch.pi*stock.double()),
        torch.sin(2*torch.pi*stock.double()/c[:, :, 10].double()),
        torch.cos(2*torch.pi*stock.double()/c[:, :, 10].double())), -1).float()
    union_difference = (1-(1-frequency.clamp(0, 1)).prod(-1))-(1-(1-origin_frequency.clamp(0, 1)).prod(-1))
    return dict(item=torch.cat((normalized, state, regime, monetary, forecast), -1),
        phase=torch.cat((normalized, phase, regime, monetary, frequency[:, :, None].float(),
                         origin_frequency[:, :, None].float()), -1),
        common=common, union=union_difference.float())


def zero_k(bundle):
    # Only these three feature columns contain K. The simulator baseline and
    # its order forecasts are already K=0; their values remain identical.
    item = bundle['item'].clone(); item[:, :, 43] = 0
    phase = bundle['phase'].clone(); phase[:, :, 40] = 0
    common = bundle['common'].clone(); common[:, 0] = 0
    return {**bundle, 'item': item, 'phase': phase, 'common': common}


class SigmaCritic(JointValue):
    """Same v3 heads/features, with direct sigma-unit outputs and no prior gain."""
    version = 'sigma_policy_v1'

    def correction(self, *args, **kwargs):
        raise RuntimeError('SigmaCritic uses sigma units: call forward/value_table, not the legacy K-scaled table helper.')

    def raw(self, bundle):
        item = self.item(bundle['item'])
        pooled = torch.cat((item.mean(1), item.min(1).values, item.max(1).values, bundle['common']), -1)
        hidden = self.pool[:-1](pooled)
        fast = self.pool[-1](hidden)[:, 0]
        item_phase = self.phase_item(bundle['phase'])
        phase = self.phase_pool(torch.cat((item_phase.mean(1), item_phase.min(1).values,
                    item_phase.max(1).values, bundle['common'][:, :3]), -1))[:, 0]
        return fast+phase+self.count_head(hidden)[:, 0]*bundle['union']

    def difference(self, bundle):
        return self.raw(bundle)-self.raw(zero_k(bundle))

    def forward(self, world, stock, price):
        base, _ = baseline_at(world, stock, price)
        effect = self.difference(features(world, stock, price))
        anchor = self.difference(features(world, torch.zeros_like(stock), price))
        return (base*world['money']).sum(-1)+world['sigma'].double()*(effect-anchor).double()


@torch.no_grad()
def cache_table(m):
    w = m['expanded']; base, _ = baseline_at(w, m['stocks'], m['prices'])
    anchor_world = take_world(m['world'], torch.zeros(3, device=m['stocks'].device, dtype=torch.long))
    return dict(current=features(w, m['stocks'], m['prices']),
        anchor=features(anchor_world, torch.zeros((3, m['stocks'].shape[1]), device=m['stocks'].device),
                        torch.arange(3, device=m['stocks'].device)),
        prices=m['prices'], base=(base*w['money']).sum(-1).reshape(3, m['s']),
        sigma=m['world']['sigma'][0].double())


def effect_table(critic, cached):
    anchor = critic.difference(cached['anchor'])
    return (critic.difference(cached['current'])-anchor[cached['prices']]).reshape_as(cached['base']).double()


def value_table(critic, cached):
    return cached['base']+cached['sigma']*effect_table(critic, cached)

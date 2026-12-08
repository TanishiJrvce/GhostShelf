"""CPU capacity probe of physically derived visit-interval mixture templates."""
import json
import time
import phase4_runtime as runtime
import torch
from phase4_sigma_batch import WorkspaceCache
from phase4_train_sigma import datasets
from phase4_clock_basis import bridge_profiles
from phase4_basket import safe_logsumexp
from run_phase4_sigma_test import peak_memory_mb


def main():
    torch.set_num_threads(1); started = time.perf_counter()
    _, validation = datasets(512); cache = WorkspaceCache(validation, 'cpu', 256*1024**2)
    rows = []
    for j in (2, 3):
        m = cache.get(j, 3); p = bridge_profiles(m['expanded'], m['stocks'], m['prices'])
        local = p['local']; sigma = m['expanded']['sigma'].double()
        local_logs = torch.log_softmax((-(local['base_q'][:, None]+p['extra'])/sigma[:, None, None, None]).masked_fill(~local['feasible'][:, None], -torch.inf), -1)
        joint = sum(local_logs[:, :, item, m['actions'][:, item]] for item in range(j))
        nonempty = (m['actions'] > 0).any(-1)
        joint = joint.masked_fill(~nonempty[None, None], -torch.inf)
        normalizer = safe_logsumexp(joint, -1)
        conditioned = joint-torch.where(torch.isfinite(normalizer), normalizer, torch.zeros_like(normalizer))[:, :, None]
        teacher = m['teacher'].reshape(-1, m['a']); trip = 1-teacher[:, 0]
        target = teacher[:, nonempty]/trip.clamp(min=1e-300)[:, None]
        components = conditioned[:, :, nonempty].detach()
        weights = torch.zeros((len(teacher), p['horizon']), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.Adam([weights], lr=.1); history = []
        for step in range(1, 601):
            optimizer.zero_grad()
            logmix = safe_logsumexp(torch.log_softmax(weights, -1)[:, :, None]+components, 1)
            clean = torch.where(torch.isfinite(logmix), logmix, torch.zeros_like(logmix))
            loss = -(teacher[:, nonempty]*clean).sum(-1).mean()
            loss.backward()
            if not torch.isfinite(weights.grad).all(): raise RuntimeError('Nonfinite clock-mixture projection gradient.')
            optimizer.step()
            if step in (1, 100, 300, 600):
                with torch.no_grad():
                    cond = safe_logsumexp(torch.log_softmax(weights, -1)[:, :, None]+components, 1).exp()
                    score = float((cond*trip[:, None]-teacher[:, nonempty]).abs().sum(-1).mean()/2)
                    history.append(dict(step=step, conditional_family_tv=score))
        row = dict(products=j, validation_setting=3, templates=p['horizon'], mean_tv_with_oracle_trip=score,
                   history=history, role='Diagnostic free per-state mixture weights; not a trained deployable policy.')
        rows.append(row); print(json.dumps(row), flush=True)
    out = runtime.OUT/'clock_basis_probe'; out.mkdir(parents=True, exist_ok=True)
    runtime.dump(out/'cpu_probe.json', dict(status='COMPLETE', seconds=time.perf_counter()-started,
        peak_cpu_mb=peak_memory_mb(), records=rows, inference_model_promoted=False))


if __name__ == '__main__': main()

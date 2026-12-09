"""Focused decomposition of remaining actor error; no training or promotion."""
import json
import time
import phase4_runtime as runtime
import torch
from phase4_sigma_actor import SigmaTripPolicy
from phase4_sigma_replay import collate, predict
from phase4_sigma_batch import WorkspaceCache
from phase4_train_sigma import datasets
from phase4_train_sigma_actor import OUT, DATA, feature_critic
from phase4_value_actor import continuation_features
from phase4_basket import take_world, local_economics


def main():
    torch.set_num_threads(1); started = time.perf_counter()
    saved = torch.load(OUT/'actor_best.pt', weights_only=True, map_location='cpu')
    actor = SigmaTripPolicy(saved['width']); actor.load_state_dict(saved['state_dict']); actor.eval()
    _, validation = datasets(512); cache = WorkspaceCache(validation, 'cpu', 256*1024**2)
    critic = feature_critic('cpu'); rows = []
    with torch.no_grad():
        for j in (2, 3):
            for i in range(8):
                r = torch.load(DATA/('validation_'+str(j))/(str(i)+'.pt'), weights_only=True, map_location='cpu')
                m = cache.get(j, i); base = m['cached']['base']; exact_delta = validation[j]['targets'][i]-base
                total = dict(raw=0., oracle_trip=0., oracle_future=0., trip_error=0.); count = 0
                for ids in torch.arange(len(r['stocks'])).split(128):
                    batch = collate([r], [ids], 'cpu'); p, logs = predict(actor, batch); teacher = batch['target']
                    trip = 1-teacher[:, 0]; condition_logs = logs[:, 1:]-torch.logsumexp(logs[:, 1:], -1, keepdim=True)
                    conditional = torch.where(torch.isfinite(condition_logs), condition_logs.exp(), 0)
                    corrected = torch.cat((teacher[:, :1], trip[:, None]*conditional), -1)
                    w = take_world(m['expanded'], ids); stock = m['stocks'][ids]; price = m['prices'][ids]
                    local = local_economics(w, stock, price)
                    oracle_future = continuation_features(critic, w, stock, price, local, exact_delta)
                    substituted = {**batch, 'future': oracle_future}
                    oracle, _ = predict(actor, substituted)
                    total['raw'] += float((p-teacher).abs().sum()/2)
                    total['oracle_trip'] += float((corrected-teacher).abs().sum()/2)
                    total['oracle_future'] += float((oracle-teacher).abs().sum()/2)
                    total['trip_error'] += float((p[:, 0]-teacher[:, 0]).abs().sum()); count += len(ids)
                rows.append(dict(products=j, setting=i, **{key: value/count for key, value in total.items()}))
    groups = {str(j): {key: sum(r[key] for r in rows if r['products'] == j)/8
                      for key in ('raw', 'oracle_trip', 'oracle_future', 'trip_error')} for j in (2, 3)}
    report = dict(status='COMPLETE', actor_step=saved['step'], device='CPU', training_updates=0,
        seconds=time.perf_counter()-started, by_products=groups, records=rows,
        interpretation='Oracle replacements are diagnostic interventions, not deployable predictions or passing results.')
    runtime.dump(OUT/'error_decomposition.json', report); print(json.dumps(report), flush=True)


if __name__ == '__main__': main()

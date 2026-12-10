"""Readable reports from completed CPU diagnostics, no policy evaluation."""
import csv,json,sys
import numpy as np
import phase4_runtime as rt
sys.path.insert(0,str(rt.ROOT/'.deps-history'))
from scipy.stats import spearmanr
OUT=rt.OUT/'diagnostics_original400_seen_distance'
def main():
 seen=json.loads((OUT/'seen_bias.json').read_text());selection=json.loads((OUT/'selection_bias.json').read_text());dist=json.loads((OUT/'distances.json').read_text())
 text=['# Step400 seen bias and training distance — diagnostic, outside original design','',
       'CPU only. No training, architecture, objective, hyperparameter or gate change. Posterior means below average the separately inferred histories:4 histories for each of8 original156 worlds;8 histories for each of16 selection worlds. Positive-K means true simulated K>0; overestimation primarily means neural posterior mean greater than exact posterior mean, with1e-8 roundoff-only sign tolerance. Counts versus truth are supplied separately.','',
       '| Set | Worlds | Positive-K worlds overestimated vs exact | Mean signed neural−exact bias, all worlds | Mean signed bias, positive-K worlds |',
       '|---|---:|---:|---:|---:|']
 for label,data in [('original156 seen',seen),('selection',selection)]:
  s=data['summary'];text.append(f"| {label} | {s['worlds']} | {s['positive_K_overestimated_vs_exact']}/{s['positive_true_K_worlds']} | {s['mean_signed_bias_vs_exact']:+.6f} | {s['positive_K_mean_signed_bias_vs_exact']:+.6f} |")
 text+=['','## Per-world K results — diagnostic, outside original design','']
 flat=[]
 for label,data in [('seen',seen),('selection',selection)]:
  text+=['',f'### {label}','', '| Seed | True K | Exact mean K | Neural mean K | Signed displacement |','|---|---:|---:|---:|---:|']
  for r in data['rows']:
   text.append(f"| {r['seed']} | {r['true_K']:.1f} | {r['exact_mean_K']:.6f} | {r['neural_mean_K']:.6f} | {r['signed_displacement']:+.6f} |")
   flat.append(dict(set=label,**{k:v for k,v in r.items() if not k.startswith('per_history')}))
 with (OUT/'world_bias.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
 text+=['','## Training-distance results — diagnostic, outside original design','',
       'Primary reference:8 original156 worlds plus102 distinct economic worlds actually exposed in history supervision by checkpoint400 (110 total). Secondary reference:original8 only. This is history-supervision coverage, not all fresh policy-training worlds. Compact-cache primitive metadata was reconstructed from its deterministic generator and checked against the cached complete cash menus.','',
       'Continuous capacities, usages, line/holding/shortage costs, quantum/order multiple, three posted prices, complete tier/pack parameters, shared K, sigma, beta and all nine price-transition probabilities use training-only population standard deviations. Per-product statistics pool all training products. Menu-type one-hot coordinates retain unit scale. Constant continuous dimensions contribute zero only when matching; mismatches are flagged out of support. Tier/pack padding sets schema only; no selection values fit means or scales.','',
       'Pairwise Euclidean distance minimizes over all6 product permutations. The world score is the mean distance to its nearest5 training worlds. Rank1 means closest. Primary error is absolute world-mean signed K displacement; an RMS-per-history sensitivity is also reported. All scalings and five neighbor IDs/distances are in distances.json.','',
       '| Reference | Spearman rho, absolute mean displacement | p | Canary rank (closest=1) | Canary mean5NN distance |','|---|---:|---:|---:|---:|']
 biases={r['seed']:r for r in selection['rows']}
 sensitivity={}
 for name,r in dist['reports'].items():
  canary=next(w for w in r['rows'] if w['canary'])
  text.append(f"| {name} | {r['spearman_rho']:.6f} | {r['spearman_p']:.6f} | {r['canary_distance_rank']:.1f}/16 | {canary['mean_5NN_distance']:.6f} |")
  rms=[float(np.sqrt(np.mean((np.array(biases[w['seed']]['per_history_neural_mean'])-biases[w['seed']]['per_history_exact_mean'])**2))) for w in r['rows']]
  rho,p=spearmanr([w['mean_5NN_distance'] for w in r['rows']],rms)
  sensitivity[name]=dict(spearman_rho_RMS=float(rho),p=float(p))
  text+=[]
 text+=['','RMS-per-history sensitivity: '+json.dumps(sensitivity),
        '', 'Interpretation: errors already exist on seen worlds, including a+1.030 K displacement. Parameter distance shows essentially no association with the magnitude of world-mean displacement in these16 selection worlds. The canary is not a parameter-distance outlier under either reference set. This does not support a simple far-from-training-primitives explanation. It does not establish the mechanism of failure or rule out poor coverage of particular stock states, basket compositions or histories. No model change follows automatically from this diagnostic.']
 for name,r in dist['reports'].items():
  text+=['',f'### Selection-world distance table: {name}','', '| Seed | Distance rank | Mean5NN distance | Absolute K displacement |','|---|---:|---:|---:|']
  for w in sorted(r['rows'],key=lambda w:w['distance_rank_ascending']):text.append(f"| {w['seed']} | {w['distance_rank_ascending']:.1f} | {w['mean_5NN_distance']:.6f} | {w['absolute_K_displacement']:.6f} |")
 rt.dump(OUT/'RMS_distance_sensitivity.json',dict(label='diagnostic, outside original design',reports=sensitivity))
 (OUT/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
 print(json.dumps(sensitivity));print(str(OUT/'report.md'))
if __name__=='__main__':main()

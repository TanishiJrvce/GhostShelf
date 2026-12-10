"""Readable diagnostic report; no inference or training."""
import csv,json
import phase4_runtime as rt
OUT=rt.OUT/'diagnostics_original400'
def main():
 t=json.loads((OUT/'tempering.json').read_text());a=json.loads((OUT/'K0_attraction.json').read_text())
 text=['# Step400: diagnostic, outside original design','',
       'Raw curves were absent. This is the approved single-split fallback, not four-fold cross-fitting. Tune tau on24 worlds (12 per basket size); evaluate on8 excluded probe worlds (4 per size,8 histories each). Those probe worlds were used in earlier checkpoint selection, so they are held out only from tau fitting, not untouched final calibration.',
       '', 'Tempering applies to the consumption-marginal K likelihood, with the original uniform K prior unchanged. The hidden-starting-stock sum and full156-week histories are unchanged. Tau is selected only by closest mean interval width on the tuning worlds; ties favor the largest tau. No gate, decoder or training configuration is changed.',
       '', '| Products | tau | Coverage before → after | Added MSE before → after | Absolute added MSE before → after | Width before → after | Exact width |',
       '|---|---:|---:|---:|---:|---:|---:|']
 for r in t['comparisons']:
  b,c=r['before'],r['after']
  text.append(f"| {r['products']} | {r['chosen_tau']} | {b['coverage90']:.2%} → {c['coverage90']:.2%} | {b['fractional_added_MSE']:.2%} → {c['fractional_added_MSE']:.2%} | {b['absolute_added_MSE']:.6f} → {c['absolute_added_MSE']:.6f} | {b['mean_interval_width']:.6f} → {c['mean_interval_width']:.6f} | {b['exact_mean_interval_width']:.6f} |")
 text+=['','## K=0 attraction — diagnostic, outside original design','',
        'Per-world posterior means and masses below are averages over8 separately inferred histories; per-history values are preserved in K0_attraction.json. Flag: mean neural mass atK0 >0.5 and exact mass <0.1. The four probe worlds are a subset of the sixteen selection worlds, not additional independent worlds. Net added-MSE shares retain negative contributions from worlds where the decoder improves error; positive-excess shares are reported separately.','']
 for name in ('selection','excluded_probe_subset'):
  r=a[name];text.append(f"- {name}: {r['collapsed_world_count']}/{r['world_count']} flagged; share of net added MSE {r['share_of_net_total_added_MSE']:.2%}; share of positive world excess {r['share_of_positive_world_excess_MSE']:.2%}.")
 text+=['','| World seed | Probe subset | Exact mean K | Neural mean K | Neural mass K0 | Exact mass K0 | Flag |','|---|---|---:|---:|---:|---:|---|']
 rows=sorted(a['selection']['worlds'],key=lambda r:r['signed_displacement'])
 for r in rows:text.append(f"| {r['seed']} | {r['probe_world']} | {r['exact_mean_K']:.6f} | {r['neural_mean_K']:.6f} | {r['neural_mass_K0']:.6f} | {r['exact_mass_K0']:.6f} | {r['K0_collapse_flag']} |")
 text+=['','Baseline CPU re-evaluation versus saved GPU selection metrics:','',*['- '+json.dumps(r['baseline_reproduction']) for r in t['comparisons']]]
 (OUT/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
 with (OUT/'K0_worlds.csv').open('w',newline='') as f:
  flat=[{k:v for k,v in r.items() if k!='per_history'} for r in rows];w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
 print(str(OUT/'report.md'))
if __name__=='__main__':main()

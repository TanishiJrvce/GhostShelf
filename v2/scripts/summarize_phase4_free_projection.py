"""Compare completed free-oracle and amortized recovery without new fits."""
import json,math
import phase4_runtime as rt
OUT=rt.OUT/'free_projection_recovery400'
def main():
 rows=[json.loads(p.read_text()) for p in sorted((OUT/'worlds').glob('*.json'))]
 if len(rows)!=16:raise RuntimeError('Wait for both forms on all eight worlds')
 seen=json.loads((rt.OUT/'diagnostics_original400_seen_distance/seen_bias.json').read_text())['rows']
 groups={}
 for name in ('runout_phi','second_runout_phi'):
  selected=[r for r in rows if r['family']==name]
  errors=[n-e for r in selected for n,e in zip(r['per_history_free'],r['per_history_exact'])]
  groups[name]=dict(K_RMS_displacement=math.sqrt(sum(x*x for x in errors)/len(errors)),mean_absolute_world_signed_bias=sum(abs(r['free_signed_displacement']) for r in selected)/8,max_world_RMS_displacement=max(r['free_RMS_displacement'] for r in selected),mean_query_action_TV=sum(r['mean_projection_TV'] for r in selected)/8,max_query_action_TV=max(r['max_projection_TV'] for r in selected),unconverged_query_scores=sum(r['unconverged_query_states'] for r in selected),scope='TV averaged equally over worlds, each world averaged over queried states with repetitions. Nonconvergence count is query scores, not unique states.')
 errors=[n-e for r in seen for n,e in zip(r['per_history_neural_mean'],r['per_history_exact_mean'])]
 groups['network400']=dict(K_RMS_displacement=math.sqrt(sum(x*x for x in errors)/len(errors)))
 rt.dump(OUT/'analysis_summary.json',dict(label='diagnostic, outside original design',worlds=8,histories_per_world=4,weeks=156,groups=groups,canary_included=False))
 report=OUT/'report.md';text=report.read_text(encoding='utf-8')
 text+='\n## Aggregate displacement — diagnostic, outside original design\n\nRMS below pools the32 histories, rather than cancelling opposite signed world biases.\n\n| Decoder | K RMS displacement from exact |\n|---|---:|\n'
 for name,r in groups.items():text+=f"| {name} | {r['K_RMS_displacement']:.9f} |\n"
 text+='\nThe concrete fitted free policies reproduce recovery much more closely than the trained network on these seen worlds. This supports an amortization/conditioning bottleneck, including insufficient inputs or optimization, rather than an unavoidable coupling-family limit on these histories. The free functions are state- and candidate-specific, so this is not proof that the current network inputs uniquely identify them. Some IPF fits reached their1000-cycle limit; feasible recovery accuracy is still constructive evidence, while residual errors cannot certify a representation lower bound. Canary world1740946 is NOT one of these eight worlds. No architecture, training or GPU changes follow automatically from this diagnostic.\n'
 report.write_text(text,encoding='utf-8');print(json.dumps(groups))
if __name__=='__main__':main()

"""Report a completed fixed-checkpoint diagnostic; no neural computation."""
import csv
import ctypes
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/p4/head4_generalisation_30000'
OUT=RUN/'fresh_recovery15000'


def main():
    api=ctypes.WinDLL('kernel32');api.GetCurrentProcess.restype=ctypes.c_void_p;api.SetPriorityClass.argtypes=[ctypes.c_void_p,ctypes.c_uint]
    if not api.SetPriorityClass(api.GetCurrentProcess(),0x40):raise ctypes.WinError()
    s=json.loads((OUT/'summary.json').read_text())
    if s['status']!='COMPLETE' or len(s['worlds'])!=32:raise RuntimeError('Incomplete diagnostic')
    rows=[]
    for world in s['worlds']:
        for step in ('400','15000'):
            m=world['metrics'][step]
            rows.append(dict(products=world['products'],seed=world['seed'],checkpoint=int(step),truth_K=world['truth_K'],
                K_RMS_displacement=m['RMS_displacement'],signed_bias=m['signed_bias'],coverage90=m['coverage90'],
                mean_interval_width=m['mean_width'],exact_coverage90=m['exact_coverage90'],exact_mean_interval_width=m['exact_mean_width'],
                zero_attraction_histories=m['collapse_vs_exact_histories'],zero_boundary_mode_histories=m['zero_boundary_mode_histories'],
                exactly_zero_mean_histories=m['zero_mean_histories'],mean_zero_posterior_mass=m['mean_zero_mass']))
    with (OUT/'world_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    lines=['# Fresh-world K recovery at fixed checkpoints400 and15000','','Diagnostic only.32 fresh worlds (16 each J2/J3),8 exact-simulated histories/world x156 weeks. Same histories and parameter/stock priors for both decoders and exact inference. Uniform joint K/usage grid prior; uniform hidden starting stock integrated exactly over deterministic supported stock paths. No new worlds or histories. CPU IDLE priority. The final30000 checkpoint remains the sole training result; these numbers do not stop, select or modify the run.','',
      'K RMS displacement is sqrt(mean((neural posterior-mean K minus exact posterior-mean K)^2)), pooled across128 histories per basket size. Signed bias uses the same displacement. Coverage measures whether the nominal90 interval covers the true simulated K. K grid0–4 in0.5 steps: discrete intervals can cover more than90% posterior mass.','',
      '| Products | Checkpoint | RMS displacement | Signed bias | Coverage90 | Interval width | Exact coverage90 | Exact width | K0 attraction histories |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for j in ('2','3'):
        for step in ('400','15000'):
            m=s['pooled'][j][step]
            lines.append(f"| {j} | {step} | {m['RMS_displacement']:.6f} | {m['signed_bias']:+.6f} | {m['coverage90']:.6f} | {m['mean_width']:.6f} | {m['exact_coverage90']:.6f} | {m['exact_mean_width']:.6f} | {m['collapse_vs_exact_histories']} |")
    lines+=['','## Fresh TV under the noise-calibration weighting','','Uniform distinct physically prefix-queried stock/price states within each candidate; uniform candidates/worlds. This is not the stationary occupancy or uniform-all-stock evaluation measure.','',
            '| Products | Step400 | Step7500 | Step15000 |','|---|---:|---:|---:|']
    for j in ('2','3'):lines.append(f"| {j} | "+' | '.join(f"{s['pooled'][j][step]['noise_aligned_TV']:.7f}" for step in ('400','7500','15000'))+' |')
    lines+=['','## Per-world recovery','','K0 attraction means neural posterior mass at K0 >0.5 while exact mass at K0 <0.1, counted separately for each history. An exactly-zero posterior mean and a boundary posterior mode are distinct quantities, also retained in world_metrics.csv and summary.json.','',
            '| J | Seed | Step | RMS | Bias | Coverage90 | Width | Exact width | K0 attraction / boundary-mode histories |','|---|---|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        lines.append(f"| {r['products']} | {r['seed']} | {r['checkpoint']} | {r['K_RMS_displacement']:.6f} | {r['signed_bias']:+.6f} | {r['coverage90']:.3f} | {r['mean_interval_width']:.4f} | {r['exact_mean_interval_width']:.4f} | {r['zero_attraction_histories']} / {r['zero_boundary_mode_histories']} |")
    lines+=['','## Checkpoint provenance','']
    for step,p in s['checkpoints'].items():lines.append(f"- Checkpoint{step}: {p['path']}; SHA256 {p['sha256']}")
    lines+=['','Full per-history estimates, signed displacements, intervals, candidate timing and exact replay checks are in fresh_recovery15000/summary.json and per-world report.json files. Candidate query-TV vectors and likelihood curves are saved in local compressed NPZ files. No neuralK recovery at any additional checkpoint is launched by this report.']
    (ROOT/'docs/phase4_fresh_K_recovery15000.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='COMPLETE',worlds=32,report='docs/phase4_fresh_K_recovery15000.md',per_world_csv='fresh_recovery15000/world_metrics.csv')))


if __name__=='__main__':main()

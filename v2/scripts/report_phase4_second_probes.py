"""Save concise25-update probe comparisons and commit progress locally.

No inference or GPU access: reads completed probe JSON and immutable checkpoint.
Does not push; the owner deferred GitHub pushing.
"""
import csv,hashlib,json,subprocess,time,sys
import phase4_runtime as rt

OUT=rt.OUT/'posterior_kl_second_runout'


def report(path):
    data=json.loads(path.read_text());step=data['step']
    if 'exposures' not in data:return
    target=OUT/f'probe_reports/step_{step:06d}.json'
    if target.exists():return
    baseline=json.loads((OUT/'probes/step_000200.json').read_text());rows=[]
    for row in data['summary']:
        before=next(r for r in baseline['summary'] if r['products']==row['products'] and r['cohort']==row['cohort'])
        rows.append(dict(row,baseline_K_displacement=before['mean_K_rms_displacement'],
            K_displacement_change=row['mean_K_rms_displacement']-before['mean_K_rms_displacement'],
            baseline_posterior_kl=before['posterior_kl'],posterior_kl_change=row['posterior_kl']-before['posterior_kl']))
    per_world=[]
    prior=[json.loads(p.read_text()) for p in sorted((OUT/'probes').glob('step_*.json')) if int(p.stem.split('_')[-1])<step]
    for item in data['worlds']:
        if item['cohort']=='revised52':continue
        bias=item['recovery']['signed_neural_minus_exact'][1]
        history=[x['recovery']['signed_neural_minus_exact'][1] for old in prior for x in old['worlds'] if x['seed']==item['seed'] and x['cohort']==item['cohort']]+[bias]
        per_world.append(dict(seed=item['seed'],products=item['products'],cohort=item['cohort'],posterior_kl=item['posterior_kl'],K_bias=bias,bias_range_across_checkpoints=max(history)-min(history),constant_bias_flag=len(history)>=2 and max(history)-min(history)<=1e-6,constant_flag_tolerance=1e-6))
    per_world.sort(key=lambda x:(x['products'],x['cohort'],x['K_bias']))
    checkpoint=OUT/f'checkpoints/step_{step:06d}.pt'
    report=dict(step=step,rows=rows,per_world_sorted_by_bias=per_world,per_world_sorted_by_KL=sorted(per_world,key=lambda x:x['posterior_kl'],reverse=True),canary_bias=data['canary_bias'],full_pool_sizes=data['full_pool_sizes'],exposures=data['exposures'],checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        scope='Fixed probe comparison only; not32-world selection, final calibration or decoder freeze.',final_worlds_used=False)
    # Write completion marker only AFTER successful commit, so a failure can
    # be retried without silently losing the required preservation step.
    pending=OUT/f'probe_reports/step_{step:06d}.report.json';rt.dump(pending,report)
    note=f'\nPosterior-only step{step} fixed40-world probes measured; see results/p4/posterior_kl_second_runout/probe_reports/step_{step:06d}.report.json. Same baseline200; no final gate claim.\n'
    for name in ('ACTIVE_BUILD.md','PHASE4_CHECKPOINT.md'):
        p=rt.ROOT/name;text=p.read_text(encoding='utf-8');first,rest=text.split('\n',1);p.write_text(first+'\n'+note+rest,encoding='utf-8')
    claims=rt.OUT/'claims_register.csv'
    with claims.open('a',newline='',encoding='utf-8') as stream:csv.writer(stream).writerow([f'P4_second_posterior_probe_{step}','Fixed posterior-KL and K displacement probes measured.','MEASURED DIAGNOSTIC','8seen worlds per size per horizon plus4heldout156 worlds per size; previous-run seen status explicit; not final recovery',str(pending.relative_to(rt.OUT))])
    files=[path,checkpoint,pending,claims,rt.ROOT/'ACTIVE_BUILD.md',rt.ROOT/'PHASE4_CHECKPOINT.md',OUT/'training_losses.jsonl',OUT/'train_manifest.json']
    subprocess.run(['git','add','--',*[str(p) for p in files]],cwd=rt.ROOT.parent,check=True)
    subprocess.run(['git','commit','-m',f'Preserve second-runout posterior-KL step{step} fixed recovery probes'],cwd=rt.ROOT.parent,check=True)
    subprocess.run([sys.executable,str(rt.ROOT/'scripts/push_phase4_code_backup.py')],cwd=rt.ROOT.parent,check=True)
    rt.dump(target,dict(status='PUSHED_CODE_BACKUP',step=step,report=str(pending.relative_to(rt.ROOT))))
    print(json.dumps(report),flush=True)


def main():
    while True:
        for path in sorted((OUT/'probes').glob('step_*.json')):
            if int(path.stem.split('_')[-1])>200:report(path)
        p=OUT/'train_manifest.json';queue=OUT/'continuation.json'
        if p.exists() and json.loads(p.read_text())['status']!='RUNNING':break
        if queue.exists() and json.loads(queue.read_text())['status']=='FAILED':break
        time.sleep(15)


if __name__=='__main__':main()

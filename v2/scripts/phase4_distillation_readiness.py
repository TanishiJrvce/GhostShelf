"""Hard pre-training reporting gate; no inference/model-accuracy gate change."""
import json
import phase4_runtime as rt
OUT=rt.OUT/'projection_distillation'
def check():
 files={'targets_manifest.json':'COMPLETE','rejection_report.json':'COMPLETE','conditioning_exact_solver_cpu.json':'PASS','world_exclusion_check.json':'PASS','conditioning_cpu.json':'PASS','distillation_loss_cpu.json':'PASS'}
 missing=[]
 for name,status in files.items():
  p=OUT/name
  if not p.exists() or json.loads(p.read_text()).get('status')!=status:missing.append(name)
 if missing:raise RuntimeError('Distillation GPU training prohibited until reports/checks pass: '+', '.join(missing))
 return dict(status='READY_FOR_TRAINER_CPU_DRY_RUN',target_rejection_report_complete=True,exact_conditioning_checks_passed=True,split_checks_passed=True)
if __name__=='__main__':print(json.dumps(check()))

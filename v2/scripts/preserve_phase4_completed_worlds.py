"""Split existing completed aggregates into durable per-world result files."""
import hashlib,json,os
from pathlib import Path
import phase4_runtime as rt
def main():
 count=0
 for name in ('posterior_kl_history','posterior_kl_second_runout'):
  out=rt.OUT/name
  for kind in ('probes','selection'):
   for source in sorted((out/kind).glob('step_*.json')):
    data=json.loads(source.read_text());step=data['step'];digest=hashlib.sha256(source.read_bytes()).hexdigest()
    for row in data.get('worlds',[]):
     target=out/'evaluation_worlds'/'completed_aggregates'/f'step_{step:06d}'/kind/f'{row["seed"]}_{row.get("cohort","selection")}_{digest[:16]}.json'
     if target.exists():continue
     target.parent.mkdir(parents=True,exist_ok=True);pending=target.with_suffix('.json.pending')
     with pending.open('w') as stream:
      json.dump(dict(status='COMPLETE',step=step,source=str(source),source_sha256=digest,world=row,scope='Preserved completed metrics; raw aggregate remains unchanged'),stream,indent=2,allow_nan=False);stream.flush();os.fsync(stream.fileno())
     pending.replace(target);count+=1
 print(json.dumps(dict(saved_world_results=count,no_evaluation_recomputed=True)))
if __name__=='__main__':main()

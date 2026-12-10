"""CPU-only canary oracle recovery, same8 selection histories and joint grid."""
import hashlib,json,sqlite3
import torch
import phase4_runtime as rt
import diagnose_phase4_free_projection_recovery as diagnostic
OUT=rt.OUT/'canary_free_projection400'
def main():
 torch.set_num_threads(1);diagnostic.OUT=OUT;OUT.mkdir(parents=True,exist_ok=True)
 source=hashlib.sha256((rt.ROOT/'scripts/phase4_free_history_projection.py').read_bytes()).hexdigest()
 db=sqlite3.connect(OUT/f'fits_{source[:16]}.sqlite');db.execute('PRAGMA journal_mode=WAL');db.execute('PRAGMA synchronous=FULL');db.execute('CREATE TABLE IF NOT EXISTS fits(id TEXT PRIMARY KEY,arrays BLOB,metrics TEXT)');db.commit()
 rt.dump(OUT/'manifest.json',dict(status='RUNNING',CPU_only=True,seed=1740946,histories=8,training_changed=False,projection_source_sha256=source))
 try:
  for kind in ('runout_phi','second_runout_phi'):diagnostic.one_world(dict(seed=1740946,histories=8,role='selection'),db,kind)
  rows=[json.loads(p.read_text()) for p in sorted((OUT/'worlds').glob('*.json'))]
  rt.dump(OUT/'summary.json',dict(label=diagnostic.LABEL,rows=rows))
  rt.dump(OUT/'manifest.json',dict(status='COMPLETE',CPU_only=True,seed=1740946,histories=8,training_changed=False))
 except BaseException as e:rt.dump(OUT/'manifest.json',dict(status='FAILED',error=str(e)));raise
 finally:db.close()
if __name__=='__main__':main()

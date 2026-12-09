"""External checkpoint probes and telemetry archive; never changes GPU trainer."""
import json,time,subprocess,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'results/p4/runout_history_v2';OUT=ROOT/'results/priority_diagnostics/online_probes';OUT.mkdir(parents=True,exist_ok=True)
def main():
    while True:
        for path in sorted((RUN/'checkpoints').glob('step_*.pt')):
            step=int(path.stem.split('_')[-1])
            if step<350:continue
            result=OUT/f'step_{step:06d}.json';complete=OUT/f'step_{step:06d}.complete.json'
            if complete.exists():continue
            subprocess.run([sys.executable,str(ROOT/'scripts/priority_A_gradients.py'),'--checkpoint',str(path),'--output',str(result)],check=True)
            complete.write_text(json.dumps(dict(status='COMPLETE',step=step,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scope='Fixed CPU probe losses/gradients; not original production minibatch gradients'),indent=2))
        source=RUN/'training_losses.jsonl'
        if source.exists():
            text=source.read_text();lines=text.splitlines(keepends=True);rows={}
            for line in lines:
                if not line.endswith('\n'):continue
                row=json.loads(line);rows[row['step']]=row
            # Last record for a repeated update wins after resume; preserve
            # original append-only trainer journal without editing it.
            target=OUT/'production_telemetry_latest_per_step.json';pending=target.with_suffix('.pending');pending.write_text(json.dumps(list(rows.values()),indent=2));pending.replace(target)
        manifest=RUN/'train_manifest.json'
        if manifest.exists() and json.loads(manifest.read_text()).get('status') in ('FAILED','COMPLETE'):break
        time.sleep(20)
if __name__=='__main__':main()

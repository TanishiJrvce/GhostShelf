"""Owner-requested external stop, only after the step400 selection is saved.

Never edits the live trainer or its configuration. Its immutable checkpoint
is already saved before selection; additionally wait for the post-selection
history write so all reporting is retained before ending the process.
"""
import argparse, hashlib, json, os, signal, shutil, time
from pathlib import Path
import phase4_runtime as rt


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--pid',type=int,required=True);args=ap.parse_args()
    out=rt.OUT/'runout_history_v2'
    while True:
        p=out/'selection/step_000400.json'
        if p.exists():
            score=json.loads(p.read_text())
            history=json.loads((out/'history.json').read_text())
            if score['step']==400 and any(r['step']==400 for r in history):break
        time.sleep(.5)
    # Target PID was inspected against the exact trainer command at launch.
    os.kill(args.pid,signal.SIGTERM)
    import torch
    torch.set_num_threads(1)
    archived=[]
    for step in (350,400):
        source=out/f'checkpoints/step_{step:06d}.pt'
        state=torch.load(source,weights_only=True,map_location='cpu')
        if state['step']!=step or not all(bool(torch.isfinite(v).all()) for v in state['state_dict'].values()):
            raise RuntimeError('Archived checkpoint is not the requested finite state.')
        target=out/f'archive_objective_revision/step_{step:06d}.pt';target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:raise RuntimeError('Archive checksum mismatch.')
        archived.append(dict(step=step,path=str(target.relative_to(rt.ROOT)),sha256=digest,optimizer_present='optimizer' in state,rng_present='rng_state' in state))
    diagnostics=out/'archive_objective_revision/diagnostics';shutil.copytree(rt.OUT.parent/'priority_diagnostics',diagnostics,dirs_exist_ok=True,ignore=shutil.ignore_patterns('B_prior_matched','online_probes'))
    result=dict(status='STOPPED_AFTER_REQUESTED_SELECTION',step=400,selection_complete=True,checkpoints=archived,reason='Owner requested objective-only posterior-KL revision from original200; no architecture change.',final_worlds_used=False)
    rt.dump(out/'owner_stop_after400.json',result)
    manifest=json.loads((out/'train_manifest.json').read_text());manifest.update(status='STOPPED_BY_OWNER',step=400,selection_complete=True);rt.dump(out/'train_manifest.json',manifest)
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()

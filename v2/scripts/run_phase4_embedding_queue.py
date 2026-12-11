"""Owner-restricted copy queue: resume A1, run A2/A3, then exit. No A4."""
import argparse
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone
import torch
import run_phase4_information_convergence as original
import resume_phase4_information_convergence as recovery
from hold_phase4_system_awake import SystemAwake


def replay_reference(folder, step):
    # Search all durable segments; a power interruption may leave no next-step
    # log. In that case compare GPU to the newly computed CPU reference.
    for file in sorted(folder.glob('training*.jsonl'), reverse=True):
        for line in file.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row['step'] == step:
                return row
    check = json.loads((folder/'resume_cpu_check.json').read_text())
    for row in check.get('CPU_references', []):
        if row['step'] == step:
            return row
    raise RuntimeError(f'No durable or CPU replay reference for {step}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('check', 'run'), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    folder = original.OUT / 'A1'
    path = original.OUT / 'embedding_only_queue.json'
    with SystemAwake() as awake:
        raw = original.data()
        if args.stage == 'check':
            actor, opt, state = recovery.restore('A1', 'cpu')
            bad = [name for name, value in actor.named_parameters() if not torch.isfinite(value).all()]
            if bad:
                raise RuntimeError(f'Nonfinite saved parameters: {bad}')
            refs=[]
            for step in range(state['step']+1, state['step']+3):
                actor.zero_grad()
                loss,tv=original.backward(actor,raw,8)
                if not torch.isfinite(recovery.grad(actor)).all():
                    raise RuntimeError('Nonfinite checkpoint CPU gradient')
                refs.append(dict(step=step,KL_before_update=loss,TV_before_update=tv))
                for group in opt.param_groups:
                    group['lr']=original.rate(step)
                opt.step()
            check=dict(status='PASS',restored_step=state['step'],optimizer_reset=False,
                       optimizer_entries=len(opt.state),CPU_references=refs,source=original.sources(),
                       resume_source_sha256=hashlib.sha256(Path(recovery.__file__).read_bytes()).hexdigest(),
                       note='No next-step log survived; CPU full gradient/update reference will be compared with GPU before continuation')
            archive_suffix='.before_recovery_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            for name in ('resume_cpu_check.json','progress.json','progress_before_resume.json','resume_manifest.json'):
                old=folder/name
                if old.exists():
                    archived=folder/(name+archive_suffix)
                    if archived.exists():raise RuntimeError(f'Preserve existing recovery archive: {archived}')
                    old.replace(archived)
            original.rt.dump(folder/'resume_cpu_check.json',check)
            # Previous elapsed metadata was corrupted; do not invent prior timing.
            original.rt.dump(folder/'progress_before_resume.json',dict(step=state['step'],seconds=0,prior_elapsed_unavailable=True))
            original.rt.dump(folder/'progress.json',dict(step=state['step'],status='CHECKPOINT_RECOVERED',TV_before_update=refs[0]['TV_before_update']))
            estimate = json.loads((original.OUT / 'timing_projection.json').read_text())
            state = torch.load(folder / 'checkpoint_latest.pt', map_location='cpu', weights_only=True)
            seconds = sum(row['projected_seconds'] * ((10000-state['step'])/10000 if row['variant']=='A1' else 1)
                          for row in estimate['rows'] if row['variant'] in ('A1', 'A2', 'A3'))
            record = dict(status='CHECKED', timestamp_UTC=datetime.now(timezone.utc).isoformat(),
                          queue=['resume A1', 'A2', 'A3'], excluded=['A4', 'A4 latency benchmark'],
                          resume_step=state['step'], optimizer_reset=False, RNG_restored=True,
                          source=original.sources(), projected_remaining_seconds=seconds,
                          estimate_minutes=seconds/60,
                          next_action_after_A3='Report and wait for owner confirmation',
                          production_changed=False, selection_worlds_used=False)
            original.rt.dump(path, record)
            print(json.dumps(record), flush=True)
            return
        record = json.loads(path.read_text())
        if record['status']!='CHECKED' or record['source']!=original.sources():
            raise RuntimeError('Restricted queue requires its passed replay check')
        record.update(status='RUNNING', keep_awake=awake.record)
        original.rt.dump(path, record)
        recovery.logged=replay_reference
        recovery.run('A1', raw, awake)
        result=json.loads((folder/'result.json').read_text())
        result['timing_note']='Seconds include this final recovery segment only; previous elapsed metadata was corrupted. TV reports retain the valid earlier checkpoints.'
        original.rt.dump(folder/'result.json',result)
        for variant in ('A2', 'A3'):
            original.run(variant, raw, awake)
        record.update(status='COMPLETE_WAITING_FOR_OWNER', completed=['A1','A2','A3'])
        original.rt.dump(path, record)
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()

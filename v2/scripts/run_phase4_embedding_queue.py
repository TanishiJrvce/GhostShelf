"""Owner-restricted copy queue: resume A1, run A2/A3, then exit. No A4."""
import argparse
import json
from datetime import datetime, timezone
import torch
import run_phase4_information_convergence as original
import resume_phase4_information_convergence as recovery
from hold_phase4_system_awake import SystemAwake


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
            recovery.cpu('A1', raw)
            progress = json.loads((folder / 'progress.json').read_text())
            original.rt.dump(folder / 'progress_before_resume.json', progress)
            estimate = json.loads((original.OUT / 'timing_projection.json').read_text())
            state = torch.load(folder / 'checkpoint_latest.pt', map_location='cpu', weights_only=True)
            seconds = sum(row['projected_seconds'] * ((10000-state['step'])/10000 if row['variant']=='A1' else 1)
                          for row in estimate['rows'] if row['variant'] in ('A1', 'A2', 'A3'))
            record = dict(status='CHECKED', timestamp_UTC=datetime.now(timezone.utc).isoformat(),
                          queue=['resume A1', 'A2', 'A3'], excluded=['A4', 'A4 latency benchmark'],
                          resume_step=state['step'], optimizer_reset=False, RNG_restored=True,
                          source=original.sources(), projected_remaining_seconds=seconds,
                          estimate_reported_to_owner_minutes='75–80 before restricted queue launch',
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
        recovery.run('A1', raw, awake)
        for variant in ('A2', 'A3'):
            original.run(variant, raw, awake)
        record.update(status='COMPLETE_WAITING_FOR_OWNER', completed=['A1','A2','A3'])
        original.rt.dump(path, record)
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()

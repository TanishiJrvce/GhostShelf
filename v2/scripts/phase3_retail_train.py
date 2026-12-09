"""CPU menu fits on independent buyer folds; preserves the frozen Phase 2 artifact."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from phase2_menu import train_file
from phase2_runtime import peak_mb


def main(folder):
    start=time.perf_counter()
    for fold in (0,1):
        print(f'Fit retail menus independently of evaluation buyers: fold {fold}',flush=True)
        pending=folder/f'menus_fold_{fold}.jsonl.pending'
        train_file(folder/f'train_fold_{fold}.csv',pending)
        pending.replace(folder/f'menus_fold_{fold}.jsonl')
    metadata=dict(seconds=round(time.perf_counter()-start,3),peak_working_set_mb=peak_mb(),device='CPU',
        learner_sha256=hashlib.sha256(Path(__file__).with_name('phase2_menu.py').read_bytes()).hexdigest())
    (folder/'training_runtime.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path)
    main(parser.parse_args().folder)

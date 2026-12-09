"""Isolated Phase 4 runtime and atomic checkpoints."""
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/p4'
DATA=ROOT/'data/simulated/phase4'
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
if sys.version_info[:2]==(3,13):sys.path.insert(0,str(ROOT/'.deps-phase4'))


def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(path.suffix+'.pending');pending.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');pending.replace(path)


def require_phase3():
    manifest=json.loads((ROOT/'results/p3/run_manifest.json').read_text())
    gate=json.loads((ROOT/'results/p3/placebo_gate.json').read_text())
    if manifest['status']!='PASS' or not gate['passed']:raise RuntimeError('The corrected Phase 3 gate has not passed.')

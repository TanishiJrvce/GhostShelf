"""Refresh presentation only, preserving and verifying estimation provenance."""
import hashlib,json,time
from pathlib import Path
from datetime import datetime,timezone
from phase3_report import build

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/p3'
manifest=json.loads((OUT/'run_manifest.json').read_text())
for relative,digest in manifest['code_sha256'].items():
    if Path(relative).name=='phase3_report.py':continue
    if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Estimation source changed: '+relative)
start=time.perf_counter();build(OUT,ROOT)
key=next(k for k in manifest['code_sha256'] if Path(k).name=='phase3_report.py')
previous=manifest['code_sha256'][key];current=hashlib.sha256((ROOT/key).read_bytes()).hexdigest()
manifest['code_sha256'][key]=current
manifest.setdefault('presentation_refreshes',[]).append(dict(utc=datetime.now(timezone.utc).isoformat(),
    source=key,previous_sha256=previous,current_sha256=current,seconds=time.perf_counter()-start,
    estimation_rerun=False,reason='Correct Markdown and describe independent buyer-fold measurement and unavailable tests.'))
pending=OUT/'run_manifest.pending';pending.write_text(json.dumps(manifest,indent=2),encoding='utf-8');pending.replace(OUT/'run_manifest.json')
print('Presentation refreshed; original estimation provenance retained.')

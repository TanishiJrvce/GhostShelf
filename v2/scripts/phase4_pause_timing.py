"""Separate intentional native suspension from elapsed measurement time.

Never changes an existing measurement or learning process. Retrospective records
remain beside the raw files; prospective timers retain both clock readings.
"""
import json
import os
from pathlib import Path
import time
from datetime import datetime,timezone
import hashlib

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/p4/head4_generalisation_30000'
JOURNAL=RUN/'requested_diagnostics/pause_intervals.jsonl'


def overlap(start,end,intervals):
    clipped=sorted((max(start,a),min(end,b)) for a,b in intervals if min(end,b)>max(start,a));merged=[]
    for a,b in clipped:
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:merged.append((a,b))
    return sum(b-a for a,b in merged)


def intervals(pid):
    result=[]
    if JOURNAL.exists():
        lines=JOURNAL.read_text().splitlines()
        for i,line in enumerate(lines):
            try:r=json.loads(line)
            except json.JSONDecodeError:
                if i==len(lines)-1:continue
                raise
            selected=(r['PID']==pid) if isinstance(pid,int) else (r.get('name')==pid)
            if selected and r.get('paused_UTC') and r.get('resumed_UTC'):
                result.append((datetime.fromisoformat(r['paused_UTC']).timestamp(),datetime.fromisoformat(r['resumed_UTC']).timestamp()))
    return result


def adjusted(raw,start,end,pid):
    pause=overlap(start,end,intervals(pid));active=raw-pause
    if active< -1e-3:raise RuntimeError('Pause duration exceeds elapsed timer; inspect clock endpoints')
    return dict(raw_wall_seconds=raw,intentional_pause_seconds=pause,active_wall_seconds=max(active,0.),worker_selector=pid,
        interval_start_UTC=datetime.fromtimestamp(start,timezone.utc).isoformat(),interval_end_UTC=datetime.fromtimestamp(end,timezone.utc).isoformat())


class PauseTimer:
    def __init__(self):self.perf=time.perf_counter();self.utc=time.time();self.pid=os.getpid()
    def finish(self):return adjusted(time.perf_counter()-self.perf,self.utc,time.time(),self.pid)


def corrected_record(path,pid):
    path=Path(path);raw=json.loads(path.read_text());end=path.stat().st_mtime
    correction=adjusted(raw['seconds'],end-raw['seconds'],end,pid)
    return dict(raw,seconds=correction['active_wall_seconds'],pause_timing=correction,
        component_timer_fields_retained_raw=[k for k in raw if k.endswith('_seconds')],
        timing_endpoint_basis='Retrospective file modification time; includes small result-write lag. Selected combined check uses direct clock endpoints.',
        raw_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def dump(path,value):
    path=Path(path);temp=path.with_suffix('.pending');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def corrected_added_summary(directory,pid='C2_grouping_variance'):
    directory=Path(directory);source=directory/'timing_summary.json';raw=json.loads(source.read_text());policies=[];histories=[]
    for r in raw['policy']:
        policies.append(corrected_record(directory/f"pair_time_{r['variant']}_{r['repeat']}.json",pid))
    for r in raw['histories']:
        histories.append(corrected_record(directory/f"history_time_J{r['products']}_H{r['histories']}_{r['grouping']}_{r['repeat']}.json",pid))
    result=dict(raw,policy=policies,histories=histories,timing_definition='Elapsed wall time excluding only documented intentional native suspensions; contention/I/O remain included',
        raw_summary_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),raw_files_unchanged=True)
    dump(directory/'timing_summary_active.json',result);return result


def check():
    tests=[(0,10,[(2,4)],2),(0,10,[(2,4),(3,6)],4),(0,10,[(-2,2),(9,12)],3),(0,10,[(12,13)],0),(0,10,[(2,4),(2,4)],2)]
    for start,end,events,expected in tests:
        if overlap(start,end,events)!=expected:raise RuntimeError('Suspension interval accounting failed')
    return dict(status='PASS',cases=len(tests),learning_processes_changed=False,raw_records_changed=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=='__main__':print(json.dumps(check()))

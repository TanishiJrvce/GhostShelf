"""Read-only event monitor; never changes trainer configuration or process state."""
import json,time,statistics
from pathlib import Path
import phase4_runtime as rt
OUT=rt.OUT/'posterior_kl_history'
STATE=OUT/'chat_monitor_state.json'
def read(path):return json.loads(path.read_text()) if path.exists() else {}
def main():
    seen=read(STATE)
    def emit(kind,data):
        rt.dump(STATE,seen);print(json.dumps(dict(kind=kind,data=data)),flush=True)
    while True:
        ram=read(OUT/'cache_ram_guard.json');paused=ram.get('status')=='PAUSED_CACHE_LOW_RAM'
        if paused and not seen.get('ram_paused',False):
            seen['ram_paused']=True;emit('CACHE_PAUSED_RAM',ram);return
        if not paused:seen['ram_paused']=False
        for name in ('cpu_manifest.json','probe_manifest.json','train_manifest.json','continuation.json'):
            record=read(OUT/name)
            if record.get('status')=='FAILED' and name not in seen.get('failures',[]):
                seen.setdefault('failures',[]).append(name);emit('FAILURE',dict(file=name,record=record));return
        cache=read(OUT/'full_cache_progress.json');p=OUT/'full_cache_progress.json'
        if cache.get('status')=='RUNNING' and p.exists() and time.time()-p.stat().st_mtime>1800 and not seen.get('cache_stall'):
            seen['cache_stall']=True;emit('CACHE_STALLED_30_MINUTES',cache);return
        if p.exists() and time.time()-p.stat().st_mtime<=1800:seen['cache_stall']=False
        queue=read(OUT/'continuation.json');preflight=read(OUT/'probe.json')
        if not seen.get('preflight') and preflight.get('status')=='PASS' and queue.get('status') in ('TRAINING','WAITING_OWNER_PROJECTED_OVER24_HOURS'):
            seen['preflight']=True;result={j:dict(median=statistics.median(r['seconds'] for r in preflight['update_timings'] if r['products']==int(j)),maximum=max(r['seconds'] for r in preflight['update_timings'] if r['products']==int(j))) for j in ('2','3')}
            emit('PREFLIGHT',dict(by_products=result,precision=preflight['precision'],projected_hours=preflight['projected_hours_to400'],training_started=queue.get('gpu_training_started'),baseline_probe_seconds=preflight['baseline_probe_seconds']));return
        baseline=read(OUT/'probes/step_000200.json')
        for path in sorted((OUT/'probes').glob('step_*.json')):
            step=int(path.stem.split('_')[-1]);probe=read(path)
            if step<=200 or step in seen.get('probes',[]) or 'exposures' not in probe:continue
            seen.setdefault('probes',[]).append(step)
            emit('PROBE',dict(step=step,summary=[r for r in probe['summary'] if r['cohort']!='revised52'],baseline=[r for r in baseline['summary'] if r['cohort']!='revised52'],canary_bias=probe['canary_bias'],full_pool_sizes=probe['full_pool_sizes']));return
        train=read(OUT/'train_manifest.json')
        if train.get('status') and train['status']!='RUNNING' and not seen.get('stopped'):
            seen['stopped']=True;emit('TRAINING_ENDED',dict(manifest=train,stop_rule=read(OUT/'stop_rule_100_updates.json')));return
        rt.dump(STATE,seen);time.sleep(5)
if __name__=='__main__':main()

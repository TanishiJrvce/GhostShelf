"""Durable JSON publication with bounded Windows sharing-conflict retry."""
import json,os,sys,time
from pathlib import Path

def dump(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);pending=path.with_suffix(path.suffix+'.pending')
 with pending.open('w',encoding='utf-8') as f:
  json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
 for attempt in range(9):
  try:pending.replace(path);return
  except PermissionError as error:
   if getattr(error,'winerror',None) not in (5,32,33) or attempt==8:raise
   print(json.dumps(dict(event='progress_replace_retry',path=str(path),attempt=attempt+1,winerror=error.winerror)),file=sys.stderr,flush=True)
   time.sleep(.02*2**attempt)

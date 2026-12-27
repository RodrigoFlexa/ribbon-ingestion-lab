import json, os
from pathlib import Path
from contextlib import contextmanager

def atomic(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(path)

def journal(path,repair=False):
    path=Path(path)
    if not path.exists():return []
    rows=[]
    with path.open('rb') as f:
        while True:
            start=f.tell();line=f.readline()
            if not line:break
            if not line.endswith(b'\n'):
                if repair:break
                return rows
            rows.append(json.loads(line))
        end=start
    if repair and path.stat().st_size!=end:
        with path.open('r+b') as f:f.truncate(end)
    return rows

def append(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('ab') as f:
        f.write((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode('utf8'));f.flush();os.fsync(f.fileno())

@contextmanager
def lock(path):
    # OS lock is released even if the process is terminated; no stale-PID race.
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            f.seek(0);f.write(b'0');f.flush();f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            try:yield
            finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:yield
            finally:fcntl.flock(f,fcntl.LOCK_UN)

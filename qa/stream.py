"""Memory-bounded JSONL readers for multi-GB full-ingestion journals."""
import json
from pathlib import Path

def records(path,repair=False):
    path=Path(path)
    if not path.exists():return
    with path.open('rb') as f:
        while True:
            pos=f.tell();line=f.readline()
            if not line:break
            if not line.endswith(b'\n'):
                if repair:
                    with path.open('r+b') as w:w.truncate(pos)
                break
            yield json.loads(line)

def prefix(path,eps,repair=False,complete=False):
    n=0
    for row in records(path,repair):
        if n>=len(eps) or row['pid']!=eps[n]['id']:raise ValueError(f'Invalid episode order: {path}')
        n+=1
    if complete and n!=len(eps):raise ValueError(f'Incomplete episode journal: {path}: {n}/{len(eps)}')
    return n

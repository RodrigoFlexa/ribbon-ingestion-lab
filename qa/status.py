"""Quick progress for full ingestion without parsing gigabytes of JSON."""
import argparse
from pathlib import Path
from data import load
from .build_full import annotation_key

def count(path):
    if not path.exists():return 0
    n=0
    with path.open('rb') as f:
        while True:
            chunk=f.read(4*1024*1024)
            if not chunk:break
            n+=chunk.count(b'\n')
    return n

def main():
    p=argparse.ArgumentParser();p.add_argument('--memory-root',type=Path,required=True);a=p.parse_args()
    cfg=load(a.memory_root/'config.json')
    for ds,n in cfg['episode_counts'].items():
        print(f'{ds}: {n} corpus passages')
        for k in dict.fromkeys(annotation_key(m) for m in cfg['memories'] if m!='legacy'):
            print(f' annotation {k:20s} {count(a.memory_root/ds/"_annotations"/(k+".jsonl")):6d}/{n}')
        for m in cfg['memories']:
            d=a.memory_root/ds/m
            done=n if m=='legacy' and (d/'raw_memory.json').exists() else count(d/'episodes.jsonl')
            print(f' memory     {m:20s} {done:6d}/{n}')
        print(' sealed: ',(a.memory_root/ds/'complete.json').exists())

if __name__=='__main__':main()

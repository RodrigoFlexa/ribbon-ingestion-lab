"""Full exported ORBIT corpus, never a gold-support-selected QA pool."""
from pathlib import Path
from data import load,digest

DATASETS=('musique','2wikimultihopqa')

def paths(root,ds):
    root=Path(root)
    if (root/'data').is_dir():root=root/'data'
    p=root/f'{ds}_corpus.json';q=root/f'{ds}_q.json'
    if not p.is_file():raise FileNotFoundError(p)
    return p,q

def episodes(root,ds):
    p,_=paths(root,ds)
    data=load(p)
    if not isinstance(data,list) or not data:raise ValueError(f'Empty or invalid corpus: {p}')
    out=[]
    for i,x in enumerate(data):
        if not isinstance(x.get('title'),str) or not isinstance(x.get('text'),str):raise ValueError(f'Invalid episode {i}')
        if 'id' in x and x['id']!=i:raise ValueError(f'Corpus id/index mismatch {i}')
        out.append(dict(id=i,title=x['title'],text=x['text']))
    return out,digest(p)

def questions(root,ds,n_passages):
    _,p=paths(root,ds);data=load(p)
    if len({q['id'] for q in data})!=len(data):raise ValueError('Duplicate question IDs')
    for q in data:
        if not isinstance(q['question'],str) or not q['gold_pids'] or any(type(i)!=int or not 0<=i<n_passages for i in q['gold_pids']):
            raise ValueError(f'Invalid question/gold passage IDs: {q["id"]}')
    return data,digest(p)

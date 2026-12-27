"""Evaluation-only paired context probes, independent of the constructed registry."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from ingestion import mention,name_score
from ingestion_eval import contains
from evidence import clean,episode_text,query
from storage import append,journal,atomic
import re

def literal(p,s):
    m=re.search(r'(?<!\w)'+re.escape(s)+r'(?!\w)',p['text'],re.I)
    if m:return mention(p['id'],p['title'],p['text'],m.start(),m.end(),'OTHER','oracle')
    if contains(p['title'],s):return mention(p['id'],p['title'],p['text'],-1,-1,'OTHER','oracle')
    return None

def cases(ds,eps,labels,max_bridges):
    by={p['id']:p for p in eps};result=[]
    if ds=='challenge':
        ls=[x for x in labels['labels'] if x['role']=='entity']
        for i,a in enumerate(ls):
            for b in ls[i+1:]:
                if a['pid']==b['pid']:continue
                same=a['label']==b['label']
                if same or name_score(a['surface'],b['surface'])>=.50:
                    result.append((a['pid'],a['surface'],b['pid'],b['surface'],'same' if same else 'different'))
    else:
        if max_bridges==0:return []
        seen=set()
        for e in labels['edges']:
            a,b,s=e['source'],e['target'],e['bridge'];k=(min(a,b),max(a,b),s)
            if k in seen:continue
            seen.add(k)
            if literal(by[a],s) and literal(by[b],s):result.append((a,s,b,s,'bridge_proxy'))
            if len(result)>=max_bridges:break
    return [(a,s,b,t,label) for a,s,b,t,label in result if literal(by[a],s) and literal(by[b],t)]

def run_oracle(ds,eps,labels,api,out,workers,max_bridges=120):
    path=out/ds/'oracle'/'pairs.jsonl';by={p['id']:p for p in eps}
    records=cases(ds,eps,labels,max_bridges)
    tasks=[(f'{i}:{policy}',case,policy) for i,case in enumerate(records) for policy in ('short','full')]
    rows=journal(path,True);known={r['id'] for r in rows}
    if len(known)!=len(rows) or not known<={x[0] for x in tasks}:raise RuntimeError('Oracle journal mismatch')
    def work(task):
        id,(a,s,b,t,label),policy=task;api.stats.clear();x,y=literal(by[a],s),literal(by[b],t)
        payload={'pair':'0','left_names':[s],'right_names':[t],
                 'left_context':clean(x['context'])[:430] if policy=='short' else episode_text(by[a]),
                 'right_context':clean(y['context'])[:430] if policy=='short' else episode_text(by[b])}
        verdict=query(api,[payload],'oracle')[0]
        return dict(id=id,policy=policy,gold=label,source=a,target=b,left=s,right=t,**verdict,cost=dict(api.stats))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(work,[t for t in tasks if t[0] not in known]):append(path,row);rows.append(row)
    summary={}
    for pol in ('short','full'):
        rr=[r for r in rows if r['policy']==pol];c=Counter((r['gold'],r['verdict']) for r in rr);cost=Counter()
        for r in rr:cost.update(r['cost'])
        summary[pol]={'n':len(rr),'matrix':{f'{a}/{b}':n for (a,b),n in c.items()},'cost':dict(cost)}
    atomic(out/ds/'oracle'/'summary.json',summary)

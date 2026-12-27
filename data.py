"""Reference cohort with exact ordered episodes; gold is evaluation-only."""
import hashlib, json, random
from pathlib import Path
from collections import defaultdict
from ingestion_eval import challenge, evaluation_edges

HERE=Path(__file__).resolve().parent
DATASETS=('musique','2wikimultihopqa')

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding='utf8'))

def stratified(qs,n,seed):
    if n>len(qs):raise ValueError(f'Requested {n}, only {len(qs)} available')
    rng=random.Random(seed);groups=defaultdict(list)
    for q in qs:groups[str(q.get('shape') or q.get('type') or len(q['gold_pids']))].append(q)
    for g in groups.values():rng.shuffle(g)
    # Proportional largest remainder, seeded ordering within each stratum.
    alloc={k:int(n*len(v)/len(qs)) for k,v in groups.items()}
    for k in sorted(groups,key=lambda k:(-(n*len(groups[k])/len(qs)-alloc[k]),k))[:n-sum(alloc.values())]:alloc[k]+=1
    selected=[q for k,g in groups.items() for q in g[:alloc[k]]];rng.shuffle(selected)
    return selected

def prepare(root, profile, n_musique, n_2wiki, seed, datasets):
    inp={};labels={};fingerprints={}
    if 'challenge' in datasets:
        eps,labs=challenge()
        if profile=='smoke':eps=eps[:5];labs=[l for l in labs if l['pid']<5]
        inp['challenge']=eps;labels['challenge']={'labels':labs}
    if profile=='smoke':return inp,labels,fingerprints
    ref=load(HERE/'reference.json');root=Path(root)
    if (root/'data').is_dir():root=root/'data'
    rng=random.Random(seed)
    for ds,n in zip(DATASETS,(n_musique,n_2wiki)):
        if ds not in datasets or n==0:continue
        paths=[root/f'{ds}_q.json',root/f'{ds}_corpus.json']
        for p in paths:
            if not p.is_file():raise FileNotFoundError(f'Missing {p}. Copy the original ORBIT question AND corpus JSON to --data-root.')
            d=digest(p);fingerprints[p.name]=d
            if profile=='reference' and d!=ref[ds]['hashes'][p.name]:raise ValueError(f'{p} differs from the frozen reference corpus. Use original data or --profile scaled.')
        qs,corpus=map(load,paths)
        if profile=='reference':
            lookup={q['id']:q for q in qs};qs=[lookup[i] for i in ref[ds]['question_ids']];ids=ref[ds]['episode_ids']
        else:
            qs=stratified(qs,n,seed);support={i for q in qs for i in q['gold_pids']}
            negatives=rng.sample(sorted(set(range(len(corpus)))-support),min(len(corpus)-len(support),max(20,round(.25*len(support)))))
            ids=sorted(support|set(negatives));rng.shuffle(ids)
        eps=[{'id':i,'title':corpus[i]['title'],'text':corpus[i]['text']} for i in ids]
        edges,skipped=evaluation_edges(ds,qs,eps)
        inp[ds]=eps;labels[ds]={'question_ids':[q['id'] for q in qs],'edges':edges,'skipped_ambiguous':skipped,
                                'questions':len(qs),'support_count':len({i for q in qs for i in q['gold_pids']})}
    return inp,labels,fingerprints

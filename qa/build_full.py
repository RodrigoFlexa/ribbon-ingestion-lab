"""Full-corpus ingestion, parallel local annotation + chronological linkage.

The pilot is deliberately not an ingestion prefix: its support-enriched selection
would change the memory's order. Only byte-identical API completions may be reused.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from collections import Counter
import argparse,copy,importlib.metadata,json,sqlite3,threading,time
import spacy
from anchored_ingestion import ProposalExtractor,annotate,DiskRegistry,consolidate as r3,replay as anchored_replay
from ingestion import RuleExtractor,Registry,integrate,replay,llm_extract
from evidence import History,consolidate
from study import METHODS,POLICIES
from data import digest,load
from storage import append,atomic,journal,lock
from vllm_client import Client
from .corpus import DATASETS,episodes,paths
from .memory import validate_rows
from .stream import records,prefix
import legacy_builder

HERE=Path(__file__).resolve().parent
DEFAULT_MEMORIES=('legacy','anchored_referential','anchored_adaptive','llm_open_relevant')
PRINT=threading.Lock()
def log(s):
    with PRINT:print(s,flush=True)

def annotation_key(method):
    if method in ('llm_extract_rule','llm_full','llm_open_relevant'):return 'open'
    if method=='deterministic':return 'rule'
    if method=='anchored_referential':return 'referential'
    if method=='anchored_local_full':return 'local_full'
    return 'short'

def import_cache(target,sources):
    if not sources:return
    db=sqlite3.connect(target)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS completions (key TEXT PRIMARY KEY, response TEXT NOT NULL)')
        for p in sources:
            p=Path(p)
            if p.is_dir():p=p/'api.sqlite'
            if not p.is_file():raise FileNotFoundError(p)
            source=sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True)
            try:
                for key,response in source.execute('SELECT key,response FROM completions'):
                    db.execute('INSERT OR IGNORE INTO completions VALUES (?,?)',(key,response))
                db.commit()
            finally:source.close()
            log(f'Imported exact-prompt cache entries from {p}')
    finally:db.close()

def configure_api(a,out):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,trust_remote_code=False,local_files_only=a.offline_tokenizer)
    return Client(out/'api.sqlite',a.url,a.model,tokenizer,a.context,a.revision,a.json_mode)

def annotate_all(ds,key,eps,api,out,workers):
    path=out/ds/'_annotations'/f'{key}.jsonl';n=prefix(path,eps,True)
    if n==len(eps):return path
    local=threading.local()
    def work(p):
        if not hasattr(local,'nlp'):
            local.nlp=spacy.load('en_core_web_sm',disable=['lemmatizer'])
            if key=='rule':local.extractor=RuleExtractor(local.nlp,eps)
            elif key!='open':local.extractor=ProposalExtractor(local.nlp,eps)
        api.stats.clear();st=time.monotonic()
        if key=='open':ms,stats=llm_extract(p,api)
        elif key=='rule':ms,stats=local.extractor.extract(p)
        else:
            proposals=local.extractor.propose(p,referential=key=='referential')
            if key=='local_full':ms,stats=annotate(p,proposals,api,chunk_limit=3500,batch_size=48,max_output=2200)
            else:ms,stats=annotate(p,proposals,api,referential=key=='referential')
            stats['proposals']=len(proposals)
        for m in ms:
            if m['surface']!=(p['title'] if m['start']<0 else p['text'][m['start']:m['end']]):raise ValueError('Non-literal annotation')
        return dict(pid=p['id'],mentions=ms,stats=stats,cost=dict(api.stats),seconds=time.monotonic()-st)
    # Bound submitted work; preserve corpus order regardless of completion order.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(n,len(eps),max(1,workers*4)):
            for row in pool.map(work,eps[start:start+workers*4]):
                append(path,row);n+=1
                if n%100==0 or n==len(eps):log(f'ANNOTATE {ds}/{key} {n}/{len(eps)}')
    return path

def link_arm(ds,method,eps,annotation_path,api,out):
    path=out/ds/method/'episodes.jsonl';n=prefix(path,eps,True)
    if n==len(eps):return
    prefix(annotation_path,eps,complete=True)
    anchored=method.startswith('anchored_') or method=='llm_open_relevant';llm=method in ('llm_extract_rule','llm_full')
    if anchored:
        reg=DiskRegistry() if method=='anchored_r3' else History(eps);anchored_replay(records(path),reg)
    else:
        reg=Registry();replay(records(path),reg,llm_groups=llm)
    for i,a in enumerate(records(annotation_path)):
        if i<n:continue
        p=eps[i];ms=a['mentions'];api.stats.clear();st=time.monotonic()
        if anchored:
            if method=='llm_open_relevant':
                for m in ms:m.update(annotation='reviewed',source_type=m['type'])
            stats=r3(ms,reg,api) if method=='anchored_r3' else consolidate(ms,reg,api,*POLICIES[method])
        else:stats=integrate(ms,reg,'llm' if method=='llm_full' else 'rule',api,llm)
        cost=Counter(a['cost']);cost.update(api.stats)
        # Full annotations are shared across arms; physical annotation cost
        # belongs to the annotation journal, not each consolidated method.
        row=dict(pid=p['id'],mentions=ms,stats={**a.get('stats',{}),**stats},cost=dict(cost),link_cost=dict(api.stats),
                 annotation_cost=a['cost'],seconds=a['seconds']+time.monotonic()-st)
        if anchored and any(m['role'] in ('value','descriptor') and m['clusters'] for m in ms):raise ValueError('Globalized literal')
        append(path,row)
        if (i+1)%25==0 or i+1==len(eps):log(f'LINK {ds}/{method} {i+1}/{len(eps)}')

def build_legacy(ds,eps,out):
    d=out/ds/'legacy';d.mkdir(parents=True,exist_ok=True);dest=d/'raw_memory.json'
    if dest.exists():
        raw=load(dest)
        if len(raw['passages'])!=len(eps) or any((x['id'],x['title'],x['text'])!=(p['id'],p['title'],p['text']) for x,p in zip(raw['passages'],eps)):raise ValueError('Legacy corpus mismatch')
        return
    source=d/'legacy_source.tmp';target=d/'legacy_memory.tmp'
    source.write_text(json.dumps([{'title':p['title'],'text':p['text']} for p in eps],ensure_ascii=True),encoding='ascii')
    legacy_builder.build(str(source),str(target));target.replace(dest);source.unlink()

def summarize(out,ds,eps,methods):
    result={}
    for method in methods:
        d=out/ds/method
        if method=='legacy':
            p=d/'raw_memory.json';result[method]={'complete':p.is_file(),'sha256':digest(p) if p.is_file() else None}
        else:
            p=d/'episodes.jsonl';prefix(p,eps,complete=True)
            logical=Counter();link=Counter()
            for row in records(p):logical.update(row['cost']);link.update(row['link_cost'])
            result[method]={'complete':True,'sha256':digest(p),'episodes':len(eps),'logical_cost':dict(logical),'link_cost':dict(link)}
    annotations={}
    for p in (out/ds/'_annotations').glob('*.jsonl'):
        c=Counter()
        for row in records(p):c.update(row['cost'])
        annotations[p.stem]=dict(c)
    atomic(out/ds/'complete.json',{'episodes':len(eps),'methods':result,'shared_annotation_cost':annotations})

def build(a):
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    import_cache(out/'api.sqlite',a.cache_from)
    api=configure_api(a,out)
    try:
        inputs={ds:episodes(a.data_root,ds) for ds in a.datasets}
        cfg={'datasets':a.datasets,'memories':a.memories,'corpus_sha256':{ds:h for ds,(p,h) in inputs.items()},
             'episode_counts':{ds:len(p) for ds,(p,h) in inputs.items()},'order':'natural_corpus_index_no_gold',
             'model':a.model,'model_root':api.model_info.get('root'),'revision':a.revision,'tokenizer':a.tokenizer,'context':a.context,
             'json_mode':api.mode,'spacy':spacy.__version__,'spacy_model':importlib.metadata.version('en-core-web-sm'),
             'source':{str(p.relative_to(HERE.parent)):digest(p) for p in [Path(__file__),HERE/'corpus.py',HERE/'memory.py',HERE/'stream.py',*[HERE.parent/n for n in ('ingestion.py','anchored_ingestion.py','evidence.py','vllm_client.py','legacy_builder.py','study.py')]]}}
        cp=out/'config.json'
        if cp.exists() and load(cp)!=cfg:raise RuntimeError('Full ingestion config/source changed: use another --out')
        if not cp.exists():atomic(cp,cfg)
        for ds,(eps,h) in inputs.items():
            log(f'FULL {ds}: {len(eps)} episodes; no evaluation questions used in ingestion')
            if 'legacy' in a.memories:build_legacy(ds,eps,out)
            keys=list(dict.fromkeys(annotation_key(m) for m in a.memories if m!='legacy'))
            ann={k:annotate_all(ds,k,eps,api,out,a.annotation_workers) for k in keys}
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                jobs=[pool.submit(link_arm,ds,m,eps,ann[annotation_key(m)],api,out) for m in a.memories if m!='legacy']
                for f in as_completed(jobs):f.result()
            summarize(out,ds,eps,a.memories);log(f'FULL MEMORY COMPLETE {ds}')
    finally:api.close()

def api_args(p):
    p.add_argument('--url',default='http://127.0.0.1:8620/v1');p.add_argument('--model',default='qwen2.5:14b')
    p.add_argument('--tokenizer',default='Qwen/Qwen2.5-14B-Instruct');p.add_argument('--offline-tokenizer',action='store_true')
    p.add_argument('--revision',default='Qwen2.5-14B-Instruct-vllm');p.add_argument('--context',type=int,default=8192)
    p.add_argument('--json-mode',choices=['auto','json_schema','json_object','plain'],default='auto')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,default=Path.home()/'orbit-assets')
    p.add_argument('--out',type=Path,required=True);p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS))
    p.add_argument('--memories',nargs='+',choices=METHODS,default=list(DEFAULT_MEMORIES))
    p.add_argument('--annotation-workers',type=int,default=16);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--cache-from',type=Path,nargs='+',default=[]);api_args(p)
    a=p.parse_args()
    if len(set(a.memories))!=len(a.memories) or len(set(a.datasets))!=len(a.datasets) or not 1<=a.annotation_workers<=64 or not 1<=a.workers<=64:p.error('Invalid or duplicate options')
    with lock(a.out/'run.lock'):build(a)

if __name__=='__main__':main()

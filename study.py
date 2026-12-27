"""Paired intrinsic Ribbon construction experiment; resume with identical command."""
from __future__ import annotations
import argparse, importlib.metadata, os, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import spacy
from ingestion import RuleExtractor,Registry,integrate,replay,llm_extract
from anchored_ingestion import ProposalExtractor,annotate,frames,DiskRegistry,consolidate as r3,replay as replay_anchored
from evidence import History,consolidate
from data import prepare,digest,load,HERE
from storage import append,atomic,journal,lock
from baselines import legacy_build
from vllm_client import Client
from report import make_report,filtered
from oracle import run_oracle

METHODS=('legacy','deterministic','llm_extract_rule','llm_full','anchored_r3','anchored_short','anchored_full',
         'anchored_relevant','anchored_wide','anchored_adaptive','anchored_hybrid','anchored_local_full','llm_open_relevant','anchored_referential')
CORE=('legacy','deterministic','llm_full','anchored_short','anchored_full','anchored_relevant','anchored_adaptive')
POLICIES={
    'anchored_short':('short',4,'name',False,False),
    'anchored_full':('full',4,'name',False,False),
    'anchored_relevant':('relevant',4,'name',False,False),
    'anchored_wide':('relevant',12,'context',False,False),
    'anchored_adaptive':('short',4,'name',True,False),
    'anchored_hybrid':('short',4,'name',True,True),
    'anchored_local_full':('relevant',4,'name',False,False),
    'llm_open_relevant':('relevant',4,'name',False,False),
    'anchored_referential':('relevant',4,'name',False,False),
}
LOG=threading.Lock()

def log(s):
    with LOG:print(s,flush=True)

def one_arm(ds,method,eps,api,out):
    d=out/ds/method;d.mkdir(parents=True,exist_ok=True);path=d/'episodes.jsonl'
    rows=journal(path,True);ids=[p['id'] for p in eps]
    if [r['pid'] for r in rows]!=ids[:len(rows)]:raise RuntimeError(f'Invalid journal prefix: {path}')
    if len(rows)==len(eps) and (d/'disks.json').exists() and (d/'alias_index.json').exists() and (d/'soft_candidates.json').exists():return
    nlp=spacy.load('en_core_web_sm',disable=['lemmatizer'])
    if method=='legacy':
        built=legacy_build(eps,nlp)
        for row in built[len(rows):]:append(path,row);rows.append(row)
    else:
        anchored=method.startswith('anchored_') or method=='llm_open_relevant';llm=method in ('llm_extract_rule','llm_full')
        if anchored:
            reg=DiskRegistry() if method=='anchored_r3' else History(eps)
            replay_anchored(rows,reg);extract=ProposalExtractor(nlp,eps)
        else:
            reg=Registry();replay(rows,reg,llm_groups=llm);extract=RuleExtractor(nlp,eps)
        for i,p in enumerate(eps[len(rows):],len(rows)+1):
            api.stats.clear();t=time.monotonic()
            if anchored:
                if method=='llm_open_relevant':
                    ms,stats=llm_extract(p,api)
                    for m in ms:
                        m['annotation']='reviewed';m['source_type']=m['type']
                else:
                    prop=extract.propose(p,referential=method=='anchored_referential')
                    if method=='anchored_local_full':ms,stats=annotate(p,prop,api,chunk_limit=3500,batch_size=48,max_output=2200)
                    else:ms,stats=annotate(p,prop,api,referential=method=='anchored_referential')
                    stats['proposals']=len(prop)
                attach=r3(ms,reg,api) if method=='anchored_r3' else consolidate(ms,reg,api,*POLICIES[method])
                stats.update(attach)
            else:
                ms,stats=llm_extract(p,api) if llm else extract.extract(p)
                stats.update(integrate(ms,reg,'llm' if method=='llm_full' else 'rule',api,llm))
            for m in ms:
                if m['surface']!=(p['title'] if m['start']<0 else p['text'][m['start']:m['end']]):raise RuntimeError('Non-literal mention')
                if anchored and m['role'] in ('value','descriptor') and m['clusters']:raise RuntimeError('Globalized literal')
            row={'pid':p['id'],'mentions':ms,'frames':frames(p,ms,nlp),'stats':stats,'cost':dict(api.stats),'seconds':time.monotonic()-t}
            append(path,row);rows.append(row)
            if i==1 or i%5==0 or i==len(eps):log(f'{ds}/{method} {i}/{len(eps)} calls={row["cost"].get("llm_calls",0)} elapsed={row["seconds"]:.1f}s')
    # In addition to immutable episodes, persist ordered darts and the disk/alias indexes.
    from collections import defaultdict
    from ingestion import norm,base
    disks=defaultdict(list);aliases=defaultdict(set);soft=defaultdict(set)
    for row in filtered(rows):
        for m in row['mentions']:
            for c in m['clusters']:
                disks[c].append(m['mid'])
                if m['role']!='entity':continue
                for n in (norm(m['surface']),base(m['surface'])):
                    if n:aliases[n].add(c)
                for s in m.get('soft_candidates',[]):
                    if c!=s:soft[c].add(s);soft[s].add(c)
    atomic(d/'disks.json',dict(disks));atomic(d/'alias_index.json',{k:sorted(v) for k,v in aliases.items()})
    atomic(d/'soft_candidates.json',{k:sorted(v) for k,v in soft.items()})
    log(f'COMPLETE {ds}/{method}')

def run(a):
    from transformers import AutoTokenizer
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    tokenizer=AutoTokenizer.from_pretrained(a.tokenizer,trust_remote_code=False,local_files_only=a.offline_tokenizer)
    api=Client(out/'api.sqlite',a.url,a.model,tokenizer,a.context,a.revision,a.json_mode)
    try:
        log(f'vLLM ready: {a.model} | JSON={api.mode} | context={a.context} | workers={a.workers}')
        if a.doctor:return
        inputs,labels,files=prepare(a.data_root,a.profile,a.n_musique,a.n_2wiki,a.seed,a.datasets)
        if not inputs:raise ValueError('No datasets selected')
        files.update({p.name:digest(p) for p in HERE.glob('*.py')});files['reference.json']=digest(HERE/'reference.json')
        cfg={'methods':a.methods,'profile':a.profile,'datasets':list(inputs),'seed':a.seed,
             'model':a.model,'model_root':api.model_info.get('root'),'model_revision':a.revision,'url':a.url,'json_mode':api.mode,
             'tokenizer':a.tokenizer,'tokenizer_commit':tokenizer.init_kwargs.get('_commit_hash'),
             'context':a.context,'spacy':spacy.__version__,'spacy_model':importlib.metadata.version('en-core-web-sm'),
             'oracle':a.oracle,'oracle_max_bridges':a.oracle_max_bridges,'files':files,
             'episode_ids':{k:[p['id'] for p in v] for k,v in inputs.items()},
             'question_ids':{k:v.get('question_ids',[]) for k,v in labels.items()}}
        cp=out/'config.json'
        if cp.exists() and load(cp)!=cfg:raise RuntimeError('Run config/source/data changed; use another --out or restore original config')
        if not cp.exists():atomic(out/'inputs.json',inputs);atomic(out/'evaluation_labels.json',labels);atomic(cp,cfg)
        for ds,eps in inputs.items():
            log(f'START {ds} ({len(eps)} episodes)')
            # An arm is chronological; only independent arms run concurrently.
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                fs={pool.submit(one_arm,ds,m,eps,api,out):m for m in a.methods}
                try:
                    for f in as_completed(fs):f.result()
                except BaseException:
                    for f in fs:f.cancel()
                    raise
            if a.oracle:run_oracle(ds,eps,labels[ds],api,out,a.workers,a.oracle_max_bridges)
            log(make_report(out))
        log('CAMPAIGN COMPLETE')
    finally:api.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--data-root',type=Path,default=Path.home()/'orbit-assets')
    p.add_argument('--url',default='http://127.0.0.1:8620/v1');p.add_argument('--model',default='qwen2.5:14b')
    p.add_argument('--tokenizer',default='Qwen/Qwen2.5-14B-Instruct');p.add_argument('--offline-tokenizer',action='store_true')
    p.add_argument('--revision',default='Qwen2.5-14B-Instruct-vllm',help='Operator supplied checkpoint/quantization tag; change if server weights/config change')
    p.add_argument('--context',type=int,default=8192);p.add_argument('--json-mode',choices=['auto','json_schema','json_object','plain'],default='auto')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--profile',choices=['smoke','reference','scaled'],default='reference')
    p.add_argument('--suite',choices=['core','all'],default='all');p.add_argument('--methods',nargs='+',choices=METHODS)
    p.add_argument('--datasets',nargs='+',choices=['challenge','musique','2wikimultihopqa'],default=['challenge','musique','2wikimultihopqa'])
    p.add_argument('--n-musique',type=int,default=100);p.add_argument('--n-2wiki',type=int,default=50);p.add_argument('--seed',type=int,default=71)
    p.add_argument('--oracle',action=argparse.BooleanOptionalAction,default=True);p.add_argument('--oracle-max-bridges',type=int,default=120)
    p.add_argument('--doctor',action='store_true')
    a=p.parse_args();a.methods=a.methods or list(CORE if a.suite=='core' else METHODS)
    if not 1<=a.workers<=64 or not 2048<=a.context<=8192 or len(set(a.methods))!=len(a.methods) or min(a.n_musique,a.n_2wiki,a.oracle_max_bridges)<0:p.error('Invalid worker/context/count/method configuration')
    if a.profile=='smoke':a.datasets=['challenge']
    if a.profile=='reference' and (a.n_musique!=100 or a.n_2wiki!=50 or a.seed!=71):p.error('Use --profile scaled to change the reference sample')
    with lock(a.out/'run.lock'):run(a)

if __name__=='__main__':main()

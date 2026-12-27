"""Full paired QA matrix on the frozen published memory/ORBIT variants."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,threading,time
from types import SimpleNamespace
import spacy,numpy as np
from data import digest,load
from storage import append,atomic,journal,lock
from .build_full import api_args,configure_api,DEFAULT_MEMORIES
from .corpus import DATASETS,episodes,questions
from .embeddings import Encoder,corpus_vectors
from .memory import load_arm
from .methods import DEFAULT_SEARCH,SEARCH,BASELINES,make_plan,run_search
from .orbit_next import RibbonIndex
from .orbit_planonly import Extractor
from .textnorm import em_score,f1_score
from .report import report

HERE=Path(__file__).resolve().parent

def metric_row(q,answer,ctx,delivered,info,cost,emb_cost,plan,elapsed):
    gold=set(q['gold_pids']);aliases=[str(q['answer']),*[str(s) for s in q.get('aliases',[])]]
    recall=lambda ids:len(gold&set(ids))/len(gold)
    return {'id':q['id'],'question':q['question'],'shape':q.get('shape',q.get('type')),'n_hops':q.get('n_hops'),
            'answer':answer,'gold_answer':q['answer'],'gold_pids':sorted(gold),'em':max(em_score(answer,a) for a in aliases),
            'f1':max(f1_score(answer,a) for a in aliases),'retrieved':ctx,'reader_ctx':delivered,
            'recall5':recall(ctx[:5]),'recall10':recall(ctx[:10]),'recall_context':recall(delivered),
            'complete':gold<=set(delivered),'pool_recall':recall(info['pool']) if 'pool' in info else None,
            'plan':plan['plan'] if plan else [],'plan_errors':plan['errors'] if plan else [],
            'plan_cost':plan['cost'] if plan else {},'cost':cost,'embedding_cost':emb_cost,
            'logical_llm':cost.get('llm_calls',0)+(plan['cost'].get('llm_calls',0) if plan else 0),
            'logical_tokens':cost.get('prompt_tokens',0)+cost.get('output_tokens',0)+(plan['cost'].get('prompt_tokens',0)+plan['cost'].get('output_tokens',0) if plan else 0),
            'physical_llm_search':cost.get('physical_calls',0),'seconds_search':elapsed,
            'info':info}

def plans_for(ds,qs,api,out,workers):
    path=out/ds/'plans.jsonl';rows=journal(path,True);by={r['id']:r for r in rows};ids=[q['id'] for q in qs]
    if [r['id'] for r in rows]!=ids[:len(rows)]:raise ValueError('Plan journal mismatch')
    def work(q):
        api.stats.clear();t=time.monotonic();plan,errors=make_plan(api,q['question'])
        return {'id':q['id'],'plan':plan,'errors':errors,'cost':dict(api.stats),'seconds':time.monotonic()-t}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(len(rows),len(qs),workers*4):
            # Only question text is provided to the planner function.
            batch=[{'id':q['id'],'question':q['question']} for q in qs[start:start+workers*4]]
            for row in pool.map(work,batch):
                append(path,row);by[row['id']]=row
                if len(by)%50==0 or len(by)==len(qs):print(f'PLAN {ds} {len(by)}/{len(qs)}',flush=True)
    return by

def execute_arm(ds,memory,methods,qs,plans,mem,index,encoder,api,out,a):
    paths={m:out/ds/memory/f'{m}.jsonl' for m in methods}
    expected={q['id'] for q in qs};done={}
    for m,path in paths.items():
        rows=journal(path,True);done[m]={r['id'] for r in rows}
        if len(done[m])!=len(rows) or not done[m]<=expected:raise RuntimeError(f'Duplicate or out-of-cohort result in {path}')
    local=threading.local()
    def work(q):
        pending=[m for m in methods if q['id'] not in done[m]]
        if not pending:return []
        p=plans.get(q['id']) if plans else None
        extractor=None;reuse={}
        if any(m in ('orbit_planonly','orbit_planreader') for m in pending):
            if not hasattr(local,'nlp'):local.nlp=spacy.load('en_core_web_sm')
            extractor=Extractor(mem,encoder,local.nlp)
        results=[]
        for m in pending:
            api.stats.clear();encoder.stats.clear();t=time.monotonic()
            # No labels, answer aliases, or gold passage IDs reach retrieval.
            pred,ctx,delivered,info=run_search(m,q['question'],p['plan'] if p else [],mem,index,encoder,api,
                        legacy_k=a.context_k or 5,witness_k=a.context_k or 7,beam=a.beam,extractor=extractor,planonly_cache=reuse)
            r=metric_row(q,pred,ctx,delivered,info,dict(api.stats),dict(encoder.stats),p,time.monotonic()-t)
            r.update(memory=memory,method=m)
            if m=='orbit_planonly' and r['cost'].get('llm_calls',0):raise RuntimeError('PlanOnly generated beyond the shared plan')
            if m!='orbit_planonly' and r['cost'].get('reader_calls',0)<1:raise RuntimeError('Reader not exercised')
            results.append((m,r))
        return results
    pending=[q for q in qs if any(q['id'] not in done[m] for m in methods)]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for start in range(0,len(pending),a.workers*2):
            # Ordered writes, bounded in-flight work. No results from partial
            # JSONL lines are counted after a crash.
            for result in pool.map(work,pending[start:start+a.workers*2]):
                for m,row in result:
                    append(paths[m],row);done[m].add(row['id'])
                    if len(done[m])%25==0 or len(done[m])==len(qs):
                        print(f'QA {ds}/{memory}/{m} {len(done[m])}/{len(qs)} | F1(last)={row["f1"]:.3f} R5(last)={row["recall5"]:.3f}',flush=True)
    print(f'QA COMPLETE {ds}/{memory}',flush=True)

def check_memory(memory_root,ds,memories,eps,h,build_cfg):
    if build_cfg['corpus_sha256'].get(ds)!=h or build_cfg['episode_counts'].get(ds)!=len(eps):
        raise ValueError('Full corpus/memory mismatch; the pilot cannot serve all questions')
    marker=memory_root/ds/'complete.json'
    if not marker.is_file():raise FileNotFoundError(f'{marker}: finish full-corpus ingestion first')
    result=load(marker)
    if result['episodes']!=len(eps):raise ValueError('Incomplete memory cohort')
    hashes={}
    for m in memories:
        r=result['methods'].get(m,{});p=memory_root/ds/m/('raw_memory.json' if m=='legacy' else 'episodes.jsonl')
        if not r.get('complete') or not p.is_file() or digest(p)!=r.get('sha256'):
            raise ValueError(f'Missing, unfinished or altered full memory: {ds}/{m}')
        hashes[m]=r['sha256']
    return hashes

def run(a):
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);root=a.memory_root.resolve()
    build_cfg=load(root/'config.json')
    memories=a.memories or build_cfg['memories']
    if any(m not in build_cfg['memories'] for m in memories):raise ValueError('A requested memory has not been built')
    data={};fingerprints={}
    for ds in a.datasets:
        eps,h=episodes(a.data_root,ds);all_q,qh=questions(a.data_root,ds,len(eps))
        # Only explicit smoke limits can reduce the exported dataset.
        qs=all_q if a.n is None else all_q[:a.n]
        if not qs:raise ValueError('Empty QA cohort')
        selected=check_memory(root,ds,memories,eps,h,build_cfg)
        data[ds]=(eps,qs,h);fingerprints[ds]={'corpus':h,'questions':qh,'memories':selected,'all_questions':len(all_q)}
    api=configure_api(a,out)
    try:
        if api.model!=build_cfg['model'] or a.revision!=build_cfg['revision']:
            raise ValueError('QA model/revision differs from full ingestion; select the same server checkpoint')
        encoder=Encoder(a.embedding_cache or out/'embeddings.sqlite',a.embed_model,a.embed_device,a.embed_revision,a.offline_encoder,a.embed_batch)
        try:
            cfg={'datasets':a.datasets,'memory_root':str(root),'memories':memories,'methods':a.methods,'baselines':list(BASELINES),
                 'identity_mode':a.identity_mode,'context_k':a.context_k,'beam':a.beam,'model':api.model,'model_root':api.model_info.get('root'),
                 'revision':a.revision,'tokenizer':a.tokenizer,'context':a.context,'json_mode':api.mode,'encoder':encoder.meta,
                 'data':fingerprints,'question_ids':{ds:[q['id'] for q in qs] for ds,(eps,qs,h) in data.items()},
                 'pilot_question_ids':{ds:load(HERE.parent/'reference.json')[ds]['question_ids'] for ds in a.datasets},
                 'pilot_reference_sha256':digest(HERE.parent/'reference.json'),
                 'source':{str(p.relative_to(HERE.parent)):digest(p) for p in [*HERE.glob('*.py'),HERE.parent/'vllm_client.py',HERE.parent/'storage.py']},
                 'protocol':'full exported corpus; all question IDs by default, same reader/encoder, retrieval limits recorded; no gold used by search'}
            cp=out/'config.json'
            if cp.exists() and load(cp)!=cfg:raise RuntimeError('Existing QA run has different corpus/model/code/options; use another --out')
            if not cp.exists():atomic(cp,cfg)
            for ds,(eps,qs,h) in data.items():
                print(f'QA {ds}: {len(qs)}/{fingerprints[ds]["all_questions"]} questions, {len(eps)} global passages',flush=True)
                emb=corpus_vectors(eps,encoder,out/ds/'corpus_embeddings.npy',h)
                flat=SimpleNamespace(P=eps,emb=emb)
                execute_arm(ds,'flat',BASELINES,qs,{},flat,None,encoder,api,out,a)
                plans=plans_for(ds,qs,api,out,a.workers)
                nlp=spacy.load('en_core_web_sm')
                for m in memories:
                    mem=load_arm(root,ds,m,eps,nlp,emb,a.identity_mode)
                    idx=RibbonIndex(mem)
                    execute_arm(ds,m,a.methods,qs,plans,mem,idx,encoder,api,out,a)
                    del idx,mem
                    report(out,write=True)
            report(out,write=True);print('QA CAMPAIGN COMPLETE',flush=True)
        finally:encoder.close()
    finally:api.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data-root',type=Path,default=Path.home()/'orbit-assets')
    p.add_argument('--memory-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--memories',nargs='+')
    p.add_argument('--methods',nargs='+',choices=SEARCH,default=list(DEFAULT_SEARCH));p.add_argument('--n',type=int,help='Explicit smoke limit per dataset; omitted = ALL questions')
    p.add_argument('--workers',type=int,default=8);p.add_argument('--identity-mode',choices=['lexical','hard'],default='lexical')
    p.add_argument('--context-k',type=int,help='Optional common passage limit; default historical 5 folded/baselines and 7 witness methods')
    p.add_argument('--beam',type=int,default=24);p.add_argument('--embedding-cache',type=Path)
    p.add_argument('--embed-model',default='intfloat/e5-base-v2');p.add_argument('--embed-device',default='cpu')
    p.add_argument('--embed-revision');p.add_argument('--offline-encoder',action='store_true');p.add_argument('--embed-batch',type=int,default=64)
    api_args(p);a=p.parse_args()
    if not 1<=a.workers<=64 or a.beam<2 or (a.context_k is not None and not 1<=a.context_k<=12) or (a.n is not None and a.n<1) or len(set(a.methods))!=len(a.methods) or len(set(a.datasets))!=len(a.datasets) or (a.memories and len(set(a.memories))!=len(a.memories)):p.error('Invalid QA options')
    with lock(a.out/'run.lock'):run(a)

if __name__=='__main__':main()

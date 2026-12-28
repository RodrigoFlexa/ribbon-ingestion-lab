"""Frozen ORBIT V3 evaluation across complete exported benchmark corpora.

No algorithm changes: delegates planner, retrieval, reader and metric to the
already-tested local V3 implementation. Adds full cohorts, interleaving,
transactional HotpotQA embeddings, resumption, and scalable paired reports.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import traceback
import urllib.request
from urllib.error import HTTPError, URLError

import numpy as np

from storage import append, atomic, journal, lock
from . import orbit_core as core, plan_local_v3 as v3
from .orbit_local_v2 import MultiRibbon
from .run_local import DEFAULT_ORBIT, Ollama, metrics, sha
from .run_local_v2 import METHODS, get_retrieval, native_plan
from .textnorm import norm

HERE=Path(__file__).resolve().parent
DATASETS=('musique','2wikimultihopqa','hotpotqa')
DEFAULT_METHODS=('rag_dense','orbit_b0','orbit_original','folded_v2','folded_multi','folded_multi_cert')
METRICS=('f1','em','recall5','recall_context','complete','logical_llm','logical_tokens','seconds')
REF='orbit_original'


class RetryOllama(Ollama):
    """Retry only transport/transient server errors; never fake an answer."""
    def request(self,path,body=None,timeout=300):
        for n in range(3):
            try:return super().request(path,body,timeout)
            except HTTPError as exc:
                if exc.code not in (408,429,500,502,503,504) or n==2:raise
                error=exc
            except (URLError,TimeoutError,ConnectionError) as exc:
                if n==2:raise
                error=exc
            self.stats['transport_retries']+=1
            print(f'Transient Ollama request {path}: {error}; retry {n+1}/2',flush=True)
            time.sleep(2**(n+1))


def read_json(path):return json.loads(path.read_text(encoding='utf8'))


def code_hashes():
    paths=(HERE/'campaign_local.py',HERE/'run_local_v2.py',HERE/'orbit_local_v2.py',HERE/'plan_local_v3.py',
           HERE/'run_local.py',HERE/'orbit_local.py',HERE/'orbit_next.py',HERE/'orbit_core.py',
           HERE/'orbit_legacy.py',HERE/'compat.py',HERE/'textnorm.py',HERE.parent/'storage.py')
    return {p.name:sha(p) for p in paths}


def file_paths(root,ds):
    return dict(corpus=root/'data'/f'{ds}_corpus.json',questions=root/'data'/f'{ds}_q.json',
                memory=root/'mem'/f'{ds}_memory.json.gz',embeddings=root/'mem'/f'{ds}_emb_ollama_nomic-embed-text.npy')


def shape(q):return str(q.get('shape',q.get('type','unknown')))


def ordered_questions(questions,seed,ds):
    """Full permutation; short prefixes are a deterministic random sample."""
    ordered=list(questions);random.Random(f'{seed}:{ds}').shuffle(ordered)
    return ordered


def inspect_inputs(root,ds,seed):
    paths=file_paths(root,ds)
    eps=read_json(paths['corpus']);qs=read_json(paths['questions'])
    if not eps or not qs or len({q['id'] for q in qs})!=len(qs):raise ValueError(f'{ds}: empty or duplicate question IDs')
    for i,p in enumerate(eps):
        if p.get('id',i)!=i or not isinstance(p.get('title'),str) or not isinstance(p.get('text'),str):raise ValueError(f'{ds}: bad episode {i}')
    for q in qs:
        if not isinstance(q.get('question'),str) or not q.get('gold_pids') or any(type(p)!=int or not 0<=p<len(eps) for p in q['gold_pids']):
            raise ValueError(f'{ds}: invalid question/support IDs')
    if not paths['memory'].is_file():raise FileNotFoundError(paths['memory'])
    ordered=ordered_questions(qs,seed,ds)
    meta=dict(episodes=len(eps),questions=len(qs),question_ids=[q['id'] for q in ordered],
        input_sha256={k:sha(p) for k,p in paths.items() if p.is_file()},
        embeddings='existing' if paths['embeddings'].is_file() else 'generate_nomic_local',
        shapes=dict(sorted((s,sum(shape(q)==s for q in qs)) for s in {shape(q) for q in qs})))
    return paths,eps,ordered,meta


def atomic_npy(path,array):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.npy.tmp')
    with tmp.open('wb') as f:np.save(f,array,allow_pickle=False);f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def build_embeddings(a,ds,paths,eps,meta,api):
    """Build missing vectors from raw text with Nomic exactly as legacy prefix.

    Batches are committed individually and validated on resume; no gold IDs,
    questions, or QA model are used. Never write the external ORBIT repository.
    """
    if meta['embeddings']=='existing':return paths['embeddings']
    directory=a.out/'assets'/ds;directory.mkdir(parents=True,exist_ok=True)
    cp=directory/'config.json';out=directory/f'{ds}_emb_ollama_nomic-embed-text.npy';batch_size=32
    spec=dict(dataset=ds,corpus_sha256=meta['input_sha256']['corpus'],episodes=len(eps),batch=batch_size,
        encoder='nomic-embed-text',encoder_digest=api.embed_info.get('digest'),document_prefix='search_document: ',
        text_format='title + ". " + text',storage='float16',normalized=True)
    if cp.exists() and read_json(cp)!=spec:raise ValueError(f'{ds}: embedding configuration differs')
    if not cp.exists():atomic(cp,spec)
    marker=directory/'complete.json'
    if marker.exists():
        m=read_json(marker)
        if not out.is_file() or sha(out)!=m.get('sha256') or m.get('episodes')!=len(eps):raise ValueError(f'{ds}: embedding completion marker mismatch')
        return out
    batch_dir=directory/'batches';batch_dir.mkdir(exist_ok=True)
    chunks=[];t=time.monotonic();api.cache.clear();api.dim=None
    for start in range(0,len(eps),batch_size):
        batch=eps[start:start+batch_size];f=batch_dir/f'{start:06}.npy';receipt=f.with_suffix('.json')
        if f.exists() and receipt.exists():
            r=read_json(receipt)
            if r.get('start')!=start or r.get('n')!=len(batch) or sha(f)!=r.get('sha256'):raise ValueError(f'{ds}: invalid committed embedding batch {start}')
            vec=np.load(f,allow_pickle=False)
        else:
            api.stats.clear();texts=[f'{p["title"]}. {p["text"]}' for p in batch]
            vec=api.vectors(texts,document=True).astype(np.float16)
            atomic_npy(f,vec);atomic(receipt,dict(start=start,n=len(batch),sha256=sha(f),cost=dict(api.stats)))
        if vec.ndim!=2 or len(vec)!=len(batch) or not np.isfinite(vec).all() or not np.allclose(np.linalg.norm(vec.astype(np.float32),axis=1),1.,atol=.005):
            raise ValueError(f'{ds}: invalid generated embedding batch {start}')
        if api.dim is not None and vec.shape[1]!=api.dim:raise ValueError('Embedding dimension changed')
        api.dim=vec.shape[1];api.cache.clear();chunks.append(vec)
        done=start+len(batch)
        if done%256==0 or done==len(eps) or start==0:
            atomic(directory/'progress.json',dict(dataset=ds,done=done,total=len(eps),seconds=time.monotonic()-t))
            print(f'EMBED {ds} {done}/{len(eps)}',flush=True)
    atomic_npy(out,np.concatenate(chunks,axis=0));atomic(marker,dict(episodes=len(eps),sha256=sha(out),dim=api.dim,encoder_digest=api.embed_info.get('digest')))
    return out


class DatasetRun:
    def __init__(self,a,ds,paths,eps,qs,meta,api):
        self.ds=ds;self.qs=qs;self.ids=[q['id'] for q in qs];self.expected=set(self.ids)
        self.out=a.out/ds;self.out.mkdir(parents=True,exist_ok=True);self.methods=a.methods
        emb=build_embeddings(a,ds,paths,eps,meta,api)
        emeta=dict(sha256=sha(emb),source=meta['embeddings'],encoder_digest=api.embed_info.get('digest'))
        config=dict(dataset=ds,question_ids=self.ids,episodes=len(eps),embeddings=emeta,input_sha256=meta['input_sha256'],
                    methods=a.methods,context_k=a.context_k,verify_budget=a.verify_budget)
        cp=self.out/'config.json'
        if cp.exists() and read_json(cp)!=config:raise ValueError(f'{ds}: dataset run mismatch')
        if not cp.exists():atomic(cp,config)
        self.mem=core.Memory(str(paths['memory']),str(emb),norm)
        mem=self.mem
        if len(mem.P)!=len(eps) or any(p['id']!=i or (p['title'],p['text'])!=(eps[i]['title'],eps[i]['text']) for i,p in enumerate(mem.P)):
            raise ValueError(f'{ds}: corpus/memory mismatch')
        if mem.emb.ndim!=2 or len(mem.emb)!=len(eps) or not np.isfinite(mem.emb).all() or not np.allclose(np.linalg.norm(mem.emb,axis=1),1.,atol=.005):
            raise ValueError(f'{ds}: invalid embeddings')
        self.index=MultiRibbon(mem)
        self.plans={kind:self._read_unique(self.out/f'plans_{kind}.jsonl') for kind in ('native','v3')}
        self.results={m:{} for m in self.methods}
        # Keep compact metrics in RAM; raw traces stay on disk. On a 3,000-Q
        # campaign re-reading full JSONL on every answer would be expensive.
        for m in self.methods:
            for r in self._read_unique(self.out/f'{m}.jsonl').values():self.results[m][r['id']]=self.compact(r)
        self.by_id={q['id']:q for q in qs}
        self.pending=[q for q in qs if any(q['id'] not in self.results[m] for m in self.methods)]
        self.cursor=0
        print(f'READY {ds}: {len(qs)} exported questions, {len(eps)} passages; {len(self.pending)} pending',flush=True)

    def _read_unique(self,path):
        rows=journal(path,True);by={r['id']:r for r in rows}
        if len(rows)!=len(by) or not set(by)<=self.expected:raise ValueError(f'Journal mismatch {path}')
        return by

    @staticmethod
    def compact(r):return {k:r[k] for k in METRICS}

    def plan(self,api,q,kind):
        by=self.plans[kind]
        if q['id'] in by:return by[q['id']]
        # Only question text passes to planning. Gold and question decomposition
        # are consumed exclusively by metrics after the reader has responded.
        api.stats.clear();t=time.monotonic()
        plan,audit=native_plan(api,q['question']) if kind=='native' else v3.make_plan(api,q['question'],self.mem)
        row=dict(id=q['id'],plan=plan,audit=audit,cost=dict(api.stats),seconds=time.monotonic()-t)
        append(self.out/f'plans_{kind}.jsonl',row);by[q['id']]=row;return row

    def step(self,a,api):
        if self.cursor>=len(self.pending):return False
        q=self.pending[self.cursor];qid=q['id'];question=q['question']
        api.cache.clear();api.dim=self.mem.emb.shape[1]
        for method in self.methods:
            if qid in self.results[method]:continue
            kind='native' if method in ('orbit_b0','orbit_original') else 'v3' if method!='rag_dense' else None
            p=self.plan(api,q,kind) if kind else None
            plan=p['plan'] if p else [];api.stats.clear();t=time.monotonic()
            ctx,info=get_retrieval(method,question,plan,self.mem,self.index,api,a)
            if len(ctx)>a.context_k or len(set(ctx))!=len(ctx) or any(type(pid)!=int or not 0<=pid<len(self.mem.P) for pid in ctx):
                raise ValueError(f'{self.ds}/{method}/{qid}: invalid retrieval IDs')
            answer,delivered,reader_audit=v3.read(api,question,self.mem,ctx,plan)
            cost=dict(api.stats);pc=p['cost'] if p else {}
            row=dict(id=qid,question=question,answer=answer,gold_answer=q['answer'],gold_pids=q['gold_pids'],shape=shape(q),
                retrieved=ctx,reader_ctx=delivered,plan=plan,plan_audit=p['audit'] if p else {},
                cost=cost,plan_cost=pc,info=info,reader_audit=reader_audit,
                seconds=time.monotonic()-t+(p['seconds'] if p else 0),
                logical_llm=cost.get('llm_calls',0)+pc.get('llm_calls',0),
                logical_tokens=sum(c.get(k,0) for c in (cost,pc) for k in ('prompt_tokens','output_tokens')),
                **metrics(q,answer,ctx,delivered))
            append(self.out/f'{method}.jsonl',row);self.results[method][qid]=self.compact(row)
            print(f'QA {self.ds}/{method} {len(self.results[method])}/{len(self.ids)} F1={row["f1"]:.2f} R@5={row["recall5"]:.2f} LLM={row["logical_llm"]}',flush=True)
        self.cursor+=1;return True

    def summarize(self,development,pilot):
        def agg(rows,ids):
            subset=[rows[i] for i in ids if i in rows];n=len(subset)
            return dict(n=n,total=len(ids),complete_run=n==len(ids),**({k:sum(r[k] for r in subset)/n for k in METRICS} if n else {}))
        methods={};pairs={};shapes=defaultdict(list)
        for q in self.qs:shapes[shape(q)].append(q['id'])
        outside=[i for i in self.ids if i not in development and i not in pilot]
        for m in self.methods:
            rows=self.results[m];methods[m]=dict(**agg(rows,self.ids),
                by_shape={s:agg(rows,ids) for s,ids in sorted(shapes.items())},outside_local_development_and_pilot=agg(rows,outside))
        for m,b in ((m,REF) for m in self.methods if m!=REF and REF in self.methods):
            a,base=self.results[m],self.results[b];common=[i for i in self.ids if i in a and i in base]
            entry=dict(n=len(common),total=len(self.ids),complete_run=len(common)==len(self.ids))
            if common:
                entry.update({k:sum(a[i][k]-base[i][k] for i in common)/len(common) for k in METRICS})
                entry['f1_wins']=sum(a[i]['f1']>base[i]['f1'] for i in common);entry['f1_ties']=sum(a[i]['f1']==base[i]['f1'] for i in common);entry['f1_losses']=sum(a[i]['f1']<base[i]['f1'] for i in common)
                if len(common)==len(self.ids):
                    # Paired bootstrap at final completion; deterministic seed.
                    rng=np.random.default_rng(2027);d=np.array([a[i]['f1']-base[i]['f1'] for i in common]);draws=[]
                    for _ in range(20):draws.extend(d[rng.integers(0,len(d),size=(100,len(d)))].mean(axis=1))
                    entry['f1_delta_ci95_percentile']=[float(x) for x in np.quantile(draws,[.025,.975])]
            pairs[f'{m} - {b}']=entry
        atomic(self.out/'summary.json',methods);atomic(self.out/'paired.json',pairs)
        return dict(methods=methods,paired=pairs)


def campaign_report(a,states,meta,development,pilot,phase):
    datasets={}
    for ds in a.datasets:
        if ds in states:datasets[ds]=states[ds].summarize(development if ds=='musique' else set(),pilot if ds=='musique' else set())
        else:datasets[ds]={'status':'waiting_for_index','total_questions':meta[ds]['questions']}
    total=sum(meta[d]['questions']*len(a.methods) for d in a.datasets)
    done=sum(r['n'] for state in datasets.values() for r in state.get('methods',{}).values())
    result=dict(phase=phase,done=done,total=total,completed=done==total,datasets=datasets,updated_at=time.strftime('%Y-%m-%dT%H:%M:%S'))
    atomic(a.out/'progress.json',result)
    lines=[f'ORBIT V3 full campaign | {done}/{total} QA records | {phase}',
           'Partial means are NOT final benchmark scores. Paired contrasts use exactly the common question IDs.']
    for ds in a.datasets:
        lines.append(f'\n{ds} — {meta[ds]["questions"]} questions, {meta[ds]["episodes"]} passages')
        methods=datasets[ds].get('methods')
        if not methods:lines.append('  waiting for index/embeddings');continue
        lines.append('Method               Done       F1      EM     R@5    Rread  Complete   Calls    Tokens')
        for m,r in methods.items():
            vals=' '.join(f'{r.get(k,0):8.3f}' for k in METRICS[:-1]) if r['n'] else '  —'
            lines.append(f'{m:20s} {r["n"]:4}/{r["total"]:<4} {vals}')
        for key,p in datasets[ds]['paired'].items():
            if p['n']:lines.append(f'  {key}: paired n={p["n"]}, delta F1={p["f1"]:+.3f}, delta R@5={p["recall5"]:+.3f}')
    # Atomic replacement avoids a half-written report while a user reads it.
    f=a.out/'comparison.txt';tmp=f.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n',encoding='utf8');tmp.replace(f)
    return result


def prior_ids(path):
    return set(read_json(path)['question_ids']) if path.is_file() else set()


def run(a):
    api=RetryOllama(a.url,a.model,'nomic-embed-text',a.context)
    info={ds:inspect_inputs(a.orbit_root,ds,a.seed) for ds in a.datasets};meta={ds:v[3] for ds,v in info.items()}
    development=prior_ids(HERE.parent/'runs/local_v2_dev3/config.json')
    pilot=prior_ids(HERE.parent/'runs/local_v3_historical10/config.json')
    manifest=dict(protocol='frozen_v3_full',datasets=a.datasets,methods=a.methods,seed=a.seed,block=a.block,
        context_k=a.context_k,verify_budget=a.verify_budget,beam=a.beam,context=a.context,
        model=a.model,model_digest=api.chat_info.get('digest'),encoder='nomic-embed-text',encoder_digest=api.embed_info.get('digest'),
        corpus=meta,local_development_ids=sorted(development),local_pilot_ids=sorted(pilot),code_sha256=code_hashes())
    cp=a.out/'config.json'
    if cp.exists() and read_json(cp)!=manifest:raise ValueError('Existing campaign has different settings, files or code. Do not mix runs.')
    if not cp.exists():atomic(cp,manifest)
    states={};missing=[]
    # Start benchmarks with already available embeddings first. The hotpot
    # asset is generated after one interleaved block to surface early QA.
    for ds,(paths,eps,qs,m) in info.items():
        if m['embeddings']=='existing' or (a.out/'assets'/ds/'complete.json').exists():states[ds]=DatasetRun(a,ds,paths,eps,qs,m,api)
        else:missing.append(ds)
    campaign_report(a,states,meta,development,pilot,'running')
    try:
        if missing:
            for ds,state in states.items():
                # On resume do not spend another warm-up block before a partially
                # generated asset; this is purely a scheduling decision.
                if not any((a.out/'assets'/d/'config.json').exists() for d in missing):
                    for _ in range(min(a.block,3)):
                        if not state.step(a,api):break
                        campaign_report(a,states,meta,development,pilot,'running')
            for ds in missing:
                campaign_report(a,states,meta,development,pilot,f'embedding {ds}')
                paths,eps,qs,m=info[ds];states[ds]=DatasetRun(a,ds,paths,eps,qs,m,api)
                campaign_report(a,states,meta,development,pilot,'running')
        rounds=0
        while True:
            changed=False
            for ds in a.datasets:
                state=states[ds]
                for _ in range(a.block):
                    if not state.step(a,api):break
                    changed=True;campaign_report(a,states,meta,development,pilot,'running')
            if not changed:break
            rounds+=1
            print(f'ROUND {rounds}: interleaved progress updated',flush=True)
        final=campaign_report(a,states,meta,development,pilot,'complete')
        if not final['completed']:raise RuntimeError('Cannot seal incomplete campaign')
        atomic(a.out/'complete.json',dict(done=final['done'],total=final['total'],config_sha256=sha(cp)))
        print(f'COMPLETE {final["done"]}/{final["total"]} QA records',flush=True)
    except KeyboardInterrupt:
        campaign_report(a,states,meta,development,pilot,'interrupted');raise
    except Exception:
        atomic(a.out/'error.json',dict(traceback=traceback.format_exc(),time=time.time()))
        campaign_report(a,states,meta,development,pilot,'failed');raise


def temporary_run(a):
    """Keep server and runner in same process tree; terminate only this server."""
    host=f'127.0.0.1:{a.temporary_ollama}';a.url=f'http://{host}'
    exe=shutil.which('ollama')
    if not exe:raise RuntimeError('Ollama executable missing')
    env=dict(os.environ,OLLAMA_HOST=host,OLLAMA_KEEP_ALIVE='5m',OLLAMA_NO_CLOUD='true')
    with (a.out/'temporary_ollama.log').open('ab') as f:
        proc=subprocess.Popen([exe,'serve'],env=env,stdout=f,stderr=f,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        try:
            for _ in range(40):
                if proc.poll() is not None:raise RuntimeError('Temporary Ollama exited; see temporary_ollama.log')
                try:
                    with urllib.request.urlopen(a.url+'/api/tags',timeout=3) as r:json.load(r)
                    break
                except (OSError,ValueError):time.sleep(1)
            else:raise RuntimeError('Temporary Ollama readiness timeout')
            atomic(a.out/'process.json',dict(python_pid=os.getpid(),ollama_pid=proc.pid,started_at=time.time(),url=a.url))
            run(a)
        finally:
            if proc.poll() is None:proc.terminate();proc.wait(timeout=15)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--orbit-root',type=Path,default=DEFAULT_ORBIT)
    p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--methods',nargs='+',choices=METHODS,default=list(DEFAULT_METHODS))
    p.add_argument('--seed',type=int,default=2027);p.add_argument('--block',type=int,default=10,help='Questions per dataset before rotating; all questions are always run')
    p.add_argument('--beam',type=int,default=16);p.add_argument('--context-k',type=int,default=5);p.add_argument('--verify-budget',type=int,default=8)
    p.add_argument('--context',type=int,default=8192);p.add_argument('--model',default='llama3.1:8b');p.add_argument('--url',default=os.getenv('OLLAMA_URL','http://127.0.0.1:11434'))
    p.add_argument('--temporary-ollama',type=int);p.add_argument('--status',action='store_true',help='Read progress only; no model or lock')
    a=p.parse_args();a.out=a.out.resolve();a.orbit_root=a.orbit_root.resolve()
    if a.status:
        print((a.out/'comparison.txt').read_text(encoding='utf8'));return
    if a.block<1 or a.beam<1 or not 1<=a.context_k<=10 or a.verify_budget<0 or a.context<4096 or len(set(a.datasets))!=len(a.datasets) or len(set(a.methods))!=len(a.methods):p.error('Invalid campaign settings')
    a.out.mkdir(parents=True,exist_ok=True)
    with lock(a.out/'run.lock'):
        if a.temporary_ollama:temporary_run(a)
        else:run(a)


if __name__=='__main__':main()

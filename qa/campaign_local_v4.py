"""Resumable three-benchmark experiment with a fixed, common reader.

Separate journals and manifest from V3. Pretrained neural relevance is soft,
not a truth certificate. The same LLM, context limit and reader are used in
all arms. Existing Nomic vectors are reused only after hash checks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
import urllib.request
from urllib.error import HTTPError, URLError

from storage import append, atomic, journal, lock
from . import campaign_local as base, orbit_local_v4 as v4
from .run_local import DEFAULT_ORBIT, metrics, sha
from .run_local_v2 import get_retrieval

METHODS = ('rag_dense','orbit_b0','orbit_original','folded_multi','hybrid_neural','orbit_neural')
HERE = Path(__file__).resolve().parent
OLD = HERE.parent/'runs/local_v3_full_3bench'


class DiagnosticAPI(base.RetryOllama):
    def request(self, path, body=None, timeout=300):
        try:
            return super().request(path, body, timeout)
        except HTTPError as exc:
            print(f'OLLAMA FAILURE {path} {exc.code}: {exc.read(1500).decode("utf8", "replace")}', flush=True)
            raise


def snapshot():
    root = Path(os.environ.get('HF_HOME',str(Path.home()/'.cache/huggingface')))/'hub/models--cross-encoder--ms-marco-MiniLM-L6-v2'
    rev = (root/'refs/main').read_text().strip()
    path = root/'snapshots'/rev
    if not (path/'model.safetensors').is_file():
        raise FileNotFoundError(f'Local reranker weights not available: {path}')
    return path


def observed_ids(ds, previous):
    ids={r['id'] for method in base.DEFAULT_METHODS for r in journal(previous/ds/f'{method}.jsonl')}
    if ds=='musique' and (previous/'config.json').exists():
        old=base.read_json(previous/'config.json')
        ids.update(old.get('local_development_ids',[]));ids.update(old.get('local_pilot_ids',[]))
    return ids


def reuse_hotpot(paths, meta, ds, previous, encoder_digest):
    if paths['embeddings'].is_file():
        return
    assets = previous/'assets'/ds
    marker = base.read_json(assets/'complete.json')
    spec = base.read_json(assets/'config.json')
    path = assets/f'{ds}_emb_ollama_nomic-embed-text.npy'
    if marker['sha256'] != sha(path) or marker['episodes'] != meta['episodes'] or marker['encoder_digest'] != encoder_digest or spec['corpus_sha256'] != meta['input_sha256']['corpus']:
        raise ValueError(f'{ds}: previous embeddings mismatch')
    paths['embeddings'] = path
    meta['embeddings'] = 'existing'
    meta['input_sha256']['embeddings'] = marker['sha256']
    meta['reused_verified_embeddings'] = True


class DatasetRun(base.DatasetRun):
    def __init__(self, a, ds, paths, eps, qs, meta, api, ranker, seen):
        super().__init__(a, ds, paths, eps, qs, meta, api)
        self.ranker = ranker
        self.bm25 = v4.BM25(self.mem)
        self.seen = set(seen)

    def summarize(self, development, pilot):
        return super().summarize(self.seen, set())

    def step(self, a, api):
        if self.cursor >= len(self.pending):
            return False
        q = self.pending[self.cursor]; qid = q['id']; question = q['question']
        api.cache.clear(); api.dim = self.mem.emb.shape[1]
        for method in self.methods:
            if qid in self.results[method]:
                continue
            kind = 'native' if method in ('orbit_b0','orbit_original') else 'v3' if method != 'rag_dense' else None
            p = self.plan(api, q, kind) if kind else None
            plan = p['plan'] if p else []
            api.stats.clear(); t = time.monotonic()
            if method in ('orbit_neural','hybrid_neural'):
                ctx, info = v4.select_evidence(question, plan, self.mem, self.index, self.bm25, api, self.ranker, a.context_k, method=='orbit_neural')
            else:
                ctx, info = get_retrieval(method, question, plan, self.mem, self.index, api, a)
            if len(ctx)>a.context_k or len(set(ctx))!=len(ctx) or any(type(i)!=int or not 0<=i<len(self.mem.P) for i in ctx):
                raise ValueError('Invalid retrieval IDs')
            answer, delivered, audit = v4.read(api, question, self.mem, ctx, plan)
            cost = dict(api.stats); pc = p['cost'] if p else {}
            row = dict(id=qid,question=question,answer=answer,gold_answer=q['answer'],gold_pids=q['gold_pids'],shape=base.shape(q),
                retrieved=ctx,reader_ctx=delivered,plan=plan,plan_audit=p['audit'] if p else {},
                cost=cost,plan_cost=pc,info=info,reader_audit=audit,seconds=time.monotonic()-t+(p['seconds'] if p else 0),
                logical_llm=cost.get('llm_calls',0)+pc.get('llm_calls',0),
                logical_tokens=sum(c.get(k,0) for c in (cost,pc) for k in ('prompt_tokens','output_tokens')),
                **metrics(q,answer,ctx,delivered))
            append(self.out/f'{method}.jsonl',row);self.results[method][qid]=self.compact(row)
            print(f'V4 {self.ds}/{method} {len(self.results[method])}/{len(self.ids)} F1={row["f1"]:.2f} R@5={row["recall5"]:.2f} sec={row["seconds"]:.1f}',flush=True)
        self.cursor+=1
        return True


def report(a, states, meta, phase):
    result=base.campaign_report(a,states,meta,set(),set(),phase)
    path=a.out/'comparison.txt'; tmp=path.with_suffix('.v4.tmp')
    tmp.write_text(path.read_text(encoding='utf8').replace('ORBIT V3 full campaign','ORBIT V4 neural campaign',1),encoding='utf8');tmp.replace(path)
    return result


def run(a):
    api=DiagnosticAPI(a.url,a.model,'nomic-embed-text',a.context)
    cp=a.out/'config.json'; prior=base.read_json(cp) if cp.exists() else None
    # Freeze the already-observed cohort on the first invocation. Subsequent
    # V3 activity cannot silently change the test partition on resume.
    seen=prior['observed_v3_ids'] if prior else {d:sorted(observed_ids(d,a.previous)) for d in a.datasets}
    info={};meta={}
    for ds in a.datasets:
        paths,eps,qs,m=base.inspect_inputs(a.orbit_root,ds,a.seed)
        reuse_hotpot(paths,m,ds,a.previous,api.embed_info.get('digest'))
        observed=set(seen[ds]); qs=sorted(qs,key=lambda q:(q['id'] in observed))
        if a.dev_only:qs=[q for q in qs if q['id'] in observed]
        if a.n:qs=qs[:a.n]
        if not qs:raise ValueError(f'Empty cohort {ds}')
        m.update(questions=len(qs),question_ids=[q['id'] for q in qs])
        info[ds]=(paths,eps,qs,m);meta[ds]=m
    snap=snapshot()
    manifest=dict(protocol='v4_soft_neural_witness',datasets=a.datasets,methods=a.methods,seed=a.seed,block=a.block,n=a.n,dev_only=a.dev_only,
        context_k=a.context_k,verify_budget=a.verify_budget,beam=a.beam,context=a.context,model=a.model,model_digest=api.chat_info.get('digest'),
        encoder='nomic-embed-text',encoder_digest=api.embed_info.get('digest'),reranker=v4.RERANKER,reranker_revision=snap.name,
        reranker_files={p.name:sha(p) for p in snap.iterdir() if p.is_file() and p.name!='README.md'},reranker_device=a.reranker_device,
        corpus=meta,observed_v3_ids=seen,code_sha256={**base.code_hashes(), 'orbit_local_v4.py':sha(HERE/'orbit_local_v4.py'), 'campaign_local_v4.py':sha(HERE/'campaign_local_v4.py')})
    if prior and prior!=manifest:raise ValueError('V4 manifest mismatch: do not mix protocols')
    if not prior:atomic(cp,manifest)
    ranker=v4.NeuralRanker(snap,a.reranker_device);states={}
    try:
        for ds,(paths,eps,qs,m) in info.items():
            states[ds]=DatasetRun(a,ds,paths,eps,qs,m,api,ranker,seen[ds])
        report(a,states,meta,'running')
        while True:
            changed=False
            for ds in a.datasets:
                for _ in range(a.block):
                    if not states[ds].step(a,api):break
                    changed=True;report(a,states,meta,'running')
            if not changed:break
        result=report(a,states,meta,'complete')
        if not result['completed']:raise RuntimeError('Incomplete V4 run')
        atomic(a.out/'complete.json',dict(done=result['done'],total=result['total'],config_sha256=sha(cp)))
    except KeyboardInterrupt:
        report(a,states,meta,'interrupted');raise
    except Exception:
        atomic(a.out/'error.json',dict(traceback=traceback.format_exc(),time=time.time()))
        report(a,states,meta,'failed');raise


def temporary_run(a):
    host=f'127.0.0.1:{a.temporary_ollama}';a.url=f'http://{host}'
    exe=shutil.which('ollama')
    if not exe:raise RuntimeError('Ollama executable missing')
    env=dict(os.environ,OLLAMA_HOST=host,OLLAMA_KEEP_ALIVE='5m',OLLAMA_NO_CLOUD='true')
    for attempt in range(1,5):
        with (a.out/'temporary_ollama.log').open('ab') as f:
            p=subprocess.Popen([exe,'serve'],env=env,stdout=f,stderr=f,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            try:
                for _ in range(40):
                    if p.poll() is not None:raise RuntimeError('Dedicated Ollama exited')
                    try:
                        with urllib.request.urlopen(a.url+'/api/tags',timeout=3) as r:json.load(r)
                        break
                    except (OSError,ValueError):time.sleep(1)
                else:raise RuntimeError('Ollama startup timeout')
                atomic(a.out/'process.json',dict(python_pid=os.getpid(),ollama_pid=p.pid,attempt=attempt,started_at=time.time()))
                run(a);return
            except (HTTPError,URLError,TimeoutError,ConnectionError) as exc:
                if attempt==4 or isinstance(exc,HTTPError) and exc.code not in (408,429,500,502,503,504):raise
                print(f'V4 restart dedicated Ollama ({attempt}/4): {exc}',flush=True)
            finally:
                if p.poll() is None:p.terminate();p.wait(timeout=15)
        time.sleep(20)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--orbit-root',type=Path,default=DEFAULT_ORBIT)
    p.add_argument('--previous',type=Path,default=OLD);p.add_argument('--datasets',nargs='+',choices=base.DATASETS,default=list(base.DATASETS))
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS));p.add_argument('--n',type=int);p.add_argument('--dev-only',action='store_true')
    p.add_argument('--seed',type=int,default=2028);p.add_argument('--block',type=int,default=5);p.add_argument('--beam',type=int,default=16)
    p.add_argument('--context-k',type=int,default=5);p.add_argument('--verify-budget',type=int,default=8);p.add_argument('--context',type=int,default=8192)
    p.add_argument('--model',default='qwen2.5:7b-instruct');p.add_argument('--reranker-device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--url',default=os.getenv('OLLAMA_URL','http://127.0.0.1:11434'));p.add_argument('--temporary-ollama',type=int);p.add_argument('--status',action='store_true')
    a=p.parse_args();a.out=a.out.resolve();a.previous=a.previous.resolve();a.orbit_root=a.orbit_root.resolve()
    if a.status:print((a.out/'comparison.txt').read_text(encoding='utf8'));return
    if a.block<1 or a.n is not None and a.n<1 or not 1<=a.context_k<=10 or len(set(a.methods))!=len(a.methods):p.error('Invalid configuration')
    a.out.mkdir(parents=True,exist_ok=True)
    with lock(a.out/'run.lock'):
        if a.temporary_ollama:temporary_run(a)
        else:run(a)


if __name__=='__main__':main()

"""ORBIT V4 on an existing vLLM service, with a consistent E5 vector space.

The local Ollama campaign is untouched. No model server is started or stopped.
Only the explicitly selected encoder/reranker devices are allocated here.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
import time
import traceback
import numpy as np

from storage import append, atomic, journal, lock
from . import campaign_local as base, campaign_local_v4 as local, orbit_local_v4 as v4
from . import orbit_legacy as legacy, plan_local_v3 as planner
from .build_full import api_args, configure_api
from .embeddings import Encoder, corpus_vectors
from .run_local import metrics, sha
from .run_local_v2 import get_retrieval, native_plan


HERE=Path(__file__).resolve().parent
METHODS=local.METHODS
RERANK_REV='233902d25c440f23af6f7d6e94d2946bac0bee0a'
STR={'type':'string'}
STRS={'type':'array','items':STR}


def object_schema(properties):
    return {'type':'object','properties':properties,'required':list(properties),'additionalProperties':False}


NATIVE=object_schema({'steps':{'type':'array','items':object_schema({'q':STR,'deps':{'type':'array','items':{'type':'integer'}},'type':STR})}})
MULTI=object_schema({'steps':{'type':'array','items':object_schema({'q':STR,'types':STRS})}})
VERIFY=object_schema({'supported':{'type':'boolean'},'answer':STR})
READ=object_schema({'facts':STRS,'answer':STR})


def schema_for(messages, stage=None):
    system=messages[0]['content']
    if system==legacy.PLAN_SYS:return NATIVE
    if system==planner.SYSTEM:return MULTI
    if system==legacy.VERIFY_SYS:return VERIFY
    if system==v4.READ_SYSTEM:return READ
    # Fail closed on an unrecognized prompt; never silently use the wrong
    # schema or a different retrieval/reader protocol.
    raise ValueError(f'Unrecognized V4 structured prompt (stage={stage})')


class API:
    """Minimal interface expected by the frozen local planner/search/reader."""
    def __init__(self,client,encoder):
        self.client=client;self.encoder=encoder
        self.embed_info={'digest':encoder.tag};self.dim=encoder.dim

    @property
    def stats(self):return self.client.stats

    def reset(self):self.client.stats.clear();self.encoder.stats.clear()

    def cost(self):return dict(self.client.stats),dict(self.encoder.stats)

    def fits(self,messages,output):return self.client.fits(messages,schema_for(messages),output)

    def obj(self,messages,num_predict=256,stage='plan'):
        schema=schema_for(messages,stage)
        with self.client.stage(stage):
            text=self.client.chat(messages,fmt=schema,num_predict=num_predict)
        try:
            result=json.loads(text)
        except (ValueError,TypeError):
            self.stats['invalid_json']+=1
            return {}
        if not isinstance(result,dict):self.stats['invalid_json']+=1;return {}
        return result

    def embed(self,text):return self.encoder.embed(text)
    def vectors(self,texts,document=False):return self.encoder.vectors(texts,document=document)


class LockedRanker:
    """One cross-encoder instance, serialize its model calls across QA workers."""
    def __init__(self,path,device):
        self.ranker=v4.NeuralRanker(path,device);self.lock=threading.Lock()

    def score(self,pairs):
        with self.lock:return self.ranker.score(pairs)


def reranker_snapshot(a):
    p=Path(a.reranker_model)
    if p.is_dir():return p.resolve()
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(a.reranker_model,revision=a.reranker_revision,local_files_only=a.offline_reranker,
        allow_patterns=['*.json','*.txt','*.safetensors','*.model']))


def input_data(a):
    datasets={};meta={}
    for ds in a.datasets:
        paths,eps,qs,m=base.inspect_inputs(a.orbit_root,ds,a.seed)
        # Existing Ollama Nomic documents are deliberately ignored; E5 is
        # used for both documents and every original/filled query.
        m['input_sha256'].pop('embeddings',None);m['embeddings']='generate_e5'
        if not a.allow_other_cohort and (len(qs)!=1000 or len(eps)!={'musique':11656,'2wikimultihopqa':6119,'hotpotqa':9811}[ds]):
            raise ValueError(f'{ds}: expected full 1000-question original corpus, got {len(qs)} questions/{len(eps)} passages; check --orbit-root')
        meta[ds]=m;datasets[ds]=(paths,eps,qs,m)
    return datasets,meta


def prepare_vectors(a,ds,paths,eps,meta,encoder):
    path=a.asset_dir/ds/'e5_corpus.npy'
    corpus_vectors(eps,encoder,path,meta['input_sha256']['corpus'])
    paths=dict(paths,embeddings=path)
    meta.update(embeddings='existing',embedding_space='e5',encoder_tag=encoder.tag)
    meta['input_sha256']['embeddings']=sha(path)
    return paths


class DatasetRun(local.DatasetRun):
    def __init__(self,a,ds,paths,eps,qs,meta,api,ranker,seen):
        super().__init__(a,ds,paths,eps,qs,meta,api,ranker,seen)
        self.write_lock=threading.Lock()
        self.local_observations_supplied=a.local_observations_supplied

    def summarize(self,development,pilot):
        result=super().summarize(development,pilot)
        if not self.local_observations_supplied:
            for row in result['methods'].values():row.pop('outside_local_development_and_pilot',None)
        # Primary mechanistic comparisons: control for neural reranker and
        # for the previous folded search and best uncertified ORBIT.
        if self.local_observations_supplied:result['local_observations_supplied']=True
        for reference in ('orbit_b0','folded_multi','hybrid_neural'):
            if 'orbit_neural' not in self.results or reference not in self.results:continue
            new,old=self.results['orbit_neural'],self.results[reference]
            common=[qid for qid in self.ids if qid in new and qid in old]
            entry=dict(n=len(common),total=len(self.ids),complete_run=len(common)==len(self.ids))
            if common:
                entry.update({k:sum(new[i][k]-old[i][k] for i in common)/len(common) for k in base.METRICS})
                dif=np.array([new[i]['f1']-old[i]['f1'] for i in common])
                entry.update(f1_wins=int((dif>0).sum()),f1_ties=int((dif==0).sum()),f1_losses=int((dif<0).sum()))
                if len(common)==len(self.ids):
                    rng=np.random.default_rng(2028);draws=[]
                    for _ in range(20):draws.extend(dif[rng.integers(0,len(dif),size=(100,len(dif)))].mean(axis=1))
                    entry['f1_delta_ci95_percentile']=[float(x) for x in np.quantile(draws,[.025,.975])]
            result['paired'][f'orbit_neural - {reference}']=entry
        atomic(self.out/'summary.json',result['methods']);atomic(self.out/'paired.json',result['paired'])
        return result

    def server_plan(self,api,q,kind):
        by=self.plans[kind];qid=q['id']
        with self.write_lock:
            if qid in by:return by[qid]
        api.reset();t=time.monotonic()
        plan,audit=native_plan(api,q['question']) if kind=='native' else planner.make_plan(api,q['question'],self.mem)
        cost,emb=api.cost()
        row=dict(id=qid,plan=plan,audit=audit,cost=cost,embedding_cost=emb,seconds=time.monotonic()-t)
        with self.write_lock:
            append(self.out/f'plans_{kind}.jsonl',row);by[qid]=row
        return row

    def work(self,a,api,q):
        qid=q['id'];question=q['question']
        for method in self.methods:
            with self.write_lock:
                if qid in self.results[method]:continue
            kind='native' if method in ('orbit_b0','orbit_original') else 'v3' if method!='rag_dense' else None
            p=self.server_plan(api,q,kind) if kind else None
            plan=p['plan'] if p else [];api.reset();t=time.monotonic()
            if method in ('hybrid_neural','orbit_neural'):
                ctx,info=v4.select_evidence(question,plan,self.mem,self.index,self.bm25,api,self.ranker,a.context_k,method=='orbit_neural')
            else:ctx,info=get_retrieval(method,question,plan,self.mem,self.index,api,a)
            if len(ctx)>a.context_k or len(set(ctx))!=len(ctx) or any(type(i)!=int or not 0<=i<len(self.mem.P) for i in ctx):raise ValueError('Invalid context IDs')
            answer,delivered,audit=v4.read(api,question,self.mem,ctx,plan)
            cost,emb=api.cost();pc=p['cost'] if p else {}
            row=dict(id=qid,question=question,answer=answer,gold_answer=q['answer'],gold_pids=q['gold_pids'],shape=base.shape(q),
                retrieved=ctx,reader_ctx=delivered,plan=plan,plan_audit=p['audit'] if p else {},cost=cost,embedding_cost=emb,
                plan_cost=pc,plan_embedding_cost=p['embedding_cost'] if p else {},info=info,reader_audit=audit,
                seconds=time.monotonic()-t+(p['seconds'] if p else 0),logical_llm=cost.get('llm_calls',0)+pc.get('llm_calls',0),
                logical_tokens=sum(c.get(k,0) for c in (cost,pc) for k in ('prompt_tokens','output_tokens')),
                **metrics(q,answer,ctx,delivered))
            # Each arm commits promptly. One scheduled worker per question;
            # no concurrently interleaved append() calls to the same JSONL.
            with self.write_lock:
                append(self.out/f'{method}.jsonl',row);self.results[method][qid]=self.compact(row)
                print(f'SERVER V4 {self.ds}/{method} {len(self.results[method])}/{len(self.ids)} F1={row["f1"]:.3f} R@5={row["recall5"]:.3f}',flush=True)


def report(a,states,meta,phase):
    result=local.report(a,states,meta,phase)
    path=a.out/'comparison.txt';tmp=path.with_suffix('.server.tmp')
    tmp.write_text(path.read_text(encoding='utf8').replace('ORBIT V4 neural campaign','ORBIT V4 vLLM/E5 campaign',1),encoding='utf8');tmp.replace(path)
    return result


def run(a):
    inputs,meta=input_data(a);a.asset_dir.mkdir(parents=True,exist_ok=True)
    client=configure_api(a,a.out)
    try:
        encoder=Encoder(a.asset_dir/'vectors.sqlite',a.embed_model,a.embed_device,a.embed_revision,a.offline_encoder,a.embed_batch)
        try:
            api=API(client,encoder);snapshot=reranker_snapshot(a);ranker=LockedRanker(snapshot,a.reranker_device)
            if a.doctor:
                v=encoder.vectors(['where is the museum?']);d=encoder.vectors(['the museum is in Paris'],document=True)
                rel=ranker.score([('where is the museum?','The museum is in Paris.'),('where is the museum?','A cloud is white.')])
                print(f'DOCTOR OK model={client.model} JSON={client.mode} context={a.context} E5={v.shape}/{d.shape} reranker={rel} assets={[(ds,m["questions"],m["episodes"]) for ds,m in meta.items()]}',flush=True)
                return
            cp=a.out/'config.json';prior=base.read_json(cp) if cp.exists() else None
            seen=prior['observed_local_ids'] if prior else {ds:[] for ds in a.datasets}
            a.local_observations_supplied=prior['local_observations_supplied'] if prior else a.observed_config is not None
            if not prior and a.observed_config:
                old=base.read_json(a.observed_config);seen={ds:old.get('observed_v3_ids',{}).get(ds,[]) for ds in a.datasets}
            # Only one process can build/replace common corpus embeddings.
            paths_by={}
            with lock(a.asset_dir/'build.lock'):
                for ds,(paths,eps,qs,m) in inputs.items():
                    paths_by[ds]=prepare_vectors(a,ds,paths,eps,m,encoder)
            model_info={k:client.model_info.get(k) for k in ('id','root','max_model_len')}
            manifest=dict(protocol='v4_vllm_e5',datasets=a.datasets,methods=a.methods,seed=a.seed,context=a.context,
                context_k=a.context_k,verify_budget=a.verify_budget,beam=a.beam,model=client.model,model_info=model_info,
                revision=a.revision,tokenizer=a.tokenizer,json_mode=client.mode,encoder=encoder.meta,encoder_tag=encoder.tag,
                reranker=a.reranker_model,reranker_revision=snapshot.name,reranker_device=a.reranker_device,
                reranker_files={p.name:sha(p) for p in sorted(snapshot.iterdir()) if p.is_file() and p.name!='README.md'},
                observed_local_ids=seen,local_observations_supplied=a.local_observations_supplied,corpus=meta,code_sha256={**base.code_hashes(),**{p.name:sha(p) for p in (
                    HERE/'orbit_local_v4.py',HERE/'campaign_local_v4.py',HERE/'campaign_server_v4.py',HERE/'embeddings.py',HERE.parent/'vllm_client.py')}})
            if prior and prior!=manifest:raise ValueError('Server V4 manifest mismatch; use a new out directory')
            if not prior:atomic(cp,manifest)
            atomic(a.out/'execution.json',dict(workers=a.workers,block=a.block,stop_after=a.stop_after,started_at=time.time()))
            states={}
            try:
                for ds,(_,eps,qs,m) in inputs.items():states[ds]=DatasetRun(a,ds,paths_by[ds],eps,qs,m,api,ranker,seen[ds])
                report(a,states,meta,'running')
                # --stop-after is a scheduling limit, not a different cohort:
                # run the first N of the frozen permutation, then resume all.
                pending={ds:[q for q in state.qs[:a.stop_after] if any(q['id'] not in state.results[m] for m in a.methods)] for ds,state in states.items()}
                with ThreadPoolExecutor(max_workers=a.workers) as pool:
                    while any(pending.values()):
                        for ds in a.datasets:
                            batch=pending[ds][:a.block];pending[ds]=pending[ds][a.block:]
                            # Consume and await all tasks before summarizing; on
                            # error the executor drains in-flight work safely.
                            list(pool.map(lambda q:states[ds].work(a,api,q),batch))
                            report(a,states,meta,'running')
                result=report(a,states,meta,'complete' if all(all(len(s.results[m])==len(s.ids) for m in a.methods) for s in states.values()) else 'paused')
                if result['completed']:atomic(a.out/'complete.json',dict(done=result['done'],total=result['total'],config_sha256=sha(cp)))
            except KeyboardInterrupt:
                report(a,states,meta,'interrupted');raise
            except Exception:
                atomic(a.out/'error.json',dict(traceback=traceback.format_exc(),time=time.time()));report(a,states,meta,'failed');raise
        finally:encoder.close()
    finally:client.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--orbit-root',type=Path,default=Path.home()/'orbit-assets')
    p.add_argument('--asset-dir',type=Path,default=Path('runs/v4_server_assets_e5'));p.add_argument('--datasets',choices=base.DATASETS,nargs='+',default=list(base.DATASETS))
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS));p.add_argument('--seed',type=int,default=2028)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--block',type=int,default=8);p.add_argument('--stop-after',type=int,help='Pause after first N questions per dataset; omit on resume to complete all')
    p.add_argument('--context-k',type=int,default=5);p.add_argument('--verify-budget',type=int,default=8);p.add_argument('--beam',type=int,default=16)
    p.add_argument('--embed-model',default='intfloat/e5-base-v2');p.add_argument('--embed-revision');p.add_argument('--embed-device',default='cpu');p.add_argument('--embed-batch',type=int,default=64);p.add_argument('--offline-encoder',action='store_true')
    p.add_argument('--reranker-model',default=v4.RERANKER);p.add_argument('--reranker-revision',default=RERANK_REV);p.add_argument('--reranker-device',choices=('cpu','cuda'),default='cpu');p.add_argument('--offline-reranker',action='store_true')
    p.add_argument('--observed-config',type=Path);p.add_argument('--allow-other-cohort',action='store_true',help='Explicitly permit different exported corpus counts (e.g. unit fixtures)')
    p.add_argument('--doctor',action='store_true');p.add_argument('--status',action='store_true');api_args(p);a=p.parse_args()
    if a.status:print((a.out/'comparison.txt').read_text(encoding='utf8'));return
    if not 1<=a.workers<=16 or a.block<1 or a.stop_after is not None and a.stop_after<1 or not 1<=a.context_k<=10 or len(set(a.methods))!=len(a.methods) or len(set(a.datasets))!=len(a.datasets):p.error('Invalid server V4 configuration')
    a.out=a.out.resolve();a.asset_dir=a.asset_dir.resolve();a.orbit_root=a.orbit_root.resolve();a.out.mkdir(parents=True,exist_ok=True)
    with lock(a.out/'run.lock'):run(a)


if __name__=='__main__':main()

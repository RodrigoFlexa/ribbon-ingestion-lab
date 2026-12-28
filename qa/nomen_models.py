"""Local, frozen discriminative models. Separate from the generative reader."""
from collections import Counter
from pathlib import Path
import json
import urllib.request
import numpy as np


class Nomic:
    def __init__(self,url,model='nomic-embed-text',cpu=False):
        self.url=url.rstrip('/');self.model=model;self.cpu=cpu;self.cache={};self.stats=Counter()

    def embed(self,q):
        key='search_query: '+q
        self.stats['embedding_queries']+=1
        if key not in self.cache:
            body={'model':self.model,'input':[key],'truncate':True,'keep_alive':'20m'}
            if self.cpu:body['options']={'num_gpu':0,'num_thread':6}
            req=urllib.request.Request(self.url+'/api/embed',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=180) as f:r=json.load(f)
            a=np.asarray(r['embeddings'][0],dtype=np.float32);n=np.linalg.norm(a)
            if not np.isfinite(n) or n<=0:raise ValueError('Invalid embedding')
            self.cache[key]=a/n;self.stats['physical_embeddings']+=1
        return self.cache[key]


class CE:
    def __init__(self,path,threads=6,device='cpu',cache_size=100000):
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        torch.set_num_threads(threads)
        self.torch=torch;self.t=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False)
        self.m=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,trust_remote_code=False).to(device).eval()
        self.device=device;self.cache={};self.stats=Counter();self.cache_size=cache_size

    def score(self,pairs):
        self.stats['logical_pairs']+=len(pairs)
        missing=list(dict.fromkeys(p for p in pairs if p not in self.cache))
        for i in range(0,len(missing),16):
            batch=missing[i:i+16];a,b=zip(*batch)
            tok=self.t(list(a),list(b),padding=True,truncation=True,max_length=256,return_tensors='pt').to(self.device)
            with self.torch.inference_mode(): scores=self.m(**tok).logits.flatten().float().cpu().numpy()
            if len(scores)!=len(batch) or not np.isfinite(scores).all():raise ValueError('Invalid CE output')
            self.cache.update(zip(batch,map(float,scores)));self.stats['physical_pairs']+=len(batch)
        result=[self.cache[p] for p in pairs]
        if len(self.cache)>self.cache_size:self.cache.clear()
        return result


class Pointer:
    """Optional local extractive QA checkpoint; never generates tokens.
    Offset mapping explicitly excludes question/special tokens. Not used in the
    mention+CE campaign if the checkpoint isn't locally present.
    """
    def __init__(self,path,device='cpu'):
        import torch
        from transformers import AutoTokenizer,AutoModelForQuestionAnswering
        self.torch=torch;self.t=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=False,use_fast=True)
        self.m=AutoModelForQuestionAnswering.from_pretrained(path,local_files_only=True,trust_remote_code=False).to(device).eval()
        self.device=device

    def spans(self,q,texts):
        from scipy.special import logsumexp
        if not texts:return []
        query=q if q.rstrip().endswith('?') else 'What is '+q+'?'
        enc=self.t([query]*len(texts),texts,padding=True,truncation='only_second',max_length=384,return_offsets_mapping=True,return_tensors='pt')
        offsets=enc.pop('offset_mapping').numpy();seqs=[enc.sequence_ids(i) for i in range(len(texts))]
        with self.torch.inference_mode():out=self.m(**enc.to(self.device))
        starts=out.start_logits.float().cpu().numpy();ends=out.end_logits.float().cpu().numpy();result=[]
        for i,seq in enumerate(seqs):
            idx=[j for j,v in enumerate(seq) if v==1 and offsets[i,j,1]>offsets[i,j,0]]
            candidates=[(float(starts[i,a]+ends[i,b]),int(offsets[i,a,0]),int(offsets[i,b,1])) for j,a in enumerate(idx) for b in idx[j:j+12]]
            if not candidates:result.append([]);continue
            z=float(logsumexp([s for s,_,_ in candidates]));result.append([(a,b,s-z) for s,a,b in sorted(candidates,reverse=True)[:18]])
        return result

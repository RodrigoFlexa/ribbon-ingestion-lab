"""One normalized E5 embedding space for corpus, queries and tau windows.

No chat embeddings, Nomic mixing, or implicit CPU fallback. Optional GPU is
separate from the existing vLLM GPU. Cached vectors are exact prompt/model keys.
"""
from collections import OrderedDict,Counter
import hashlib,json,sqlite3,threading
from pathlib import Path
import numpy as np

class Encoder:
    def __init__(self,path,model='intfloat/e5-base-v2',device='cpu',revision=None,offline=False,batch=64,max_length=512):
        import torch
        from transformers import AutoModel,AutoTokenizer
        self.torch=torch;self.device=device;self.batch=batch;self.max_length=max_length
        if device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Requested CUDA encoder, but CUDA is unavailable')
        if batch<1 or not 64<=max_length<=512:raise ValueError('Invalid embedding budget')
        self.tokenizer=AutoTokenizer.from_pretrained(model,revision=revision,local_files_only=offline,trust_remote_code=False)
        self.model=AutoModel.from_pretrained(model,revision=revision,local_files_only=offline,trust_remote_code=False).to(device).eval()
        resolved=getattr(self.model.config,'_commit_hash',None)
        self.meta={'model':model,'requested_revision':revision,'resolved_revision':resolved,
                   'pooling':'attention_mask_mean_l2','prefixes':['query: ','passage: '],
                   'max_length':max_length,'hidden_size':self.model.config.hidden_size,'dtype':'float32',
                   'device_type':device.split(':')[0],'torch_version':str(torch.__version__)}
        if Path(model).is_dir():
            from data import digest
            files=sorted(p for p in Path(model).iterdir() if p.is_file() and p.suffix in ('.json','.safetensors','.bin','.txt','.model'))
            self.meta['local_files']={p.name:digest(p) for p in files}
        self.tag=hashlib.sha256(json.dumps(self.meta,sort_keys=True).encode()).hexdigest()
        self.dim=self.model.config.hidden_size
        self.lock=threading.RLock();self.local=threading.local();self.cache=OrderedDict()
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(path,timeout=60,check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vec BLOB NOT NULL)')
        self.db.commit()
    @property
    def stats(self):
        if not hasattr(self.local,'stats'):self.local.stats=Counter()
        return self.local.stats
    def key(self,text):
        return hashlib.sha256((self.tag+'\0'+text).encode('utf8')).hexdigest()
    def _encode(self,strings):
        t=self.torch
        with t.inference_mode():
            tok=self.tokenizer(strings,padding=True,truncation=True,max_length=self.max_length,return_tensors='pt').to(self.device)
            state=self.model(**tok).last_hidden_state.float()
            mask=tok['attention_mask'].unsqueeze(-1)
            mean=(state*mask).sum(1)/mask.sum(1).clamp(min=1)
            arr=t.nn.functional.normalize(mean,p=2,dim=1).cpu().numpy().astype('<f4')
        if arr.shape!=(len(strings),self.dim) or not np.isfinite(arr).all():raise RuntimeError('Invalid vectors')
        return arr
    def vectors(self,texts,document=False):
        texts=[('passage: ' if document else 'query: ')+str(x) for x in texts]
        if not texts:return np.zeros((0,self.dim),dtype=np.float32)
        ks=[self.key(t) for t in texts];found={};missing={}
        self.stats['embedding_texts']+=len(texts)
        with self.lock:
            for k,s in dict(zip(ks,texts)).items():
                if k in self.cache:
                    found[k]=self.cache[k];self.cache.move_to_end(k);continue
                hit=self.db.execute('SELECT vec FROM vectors WHERE key=?',(k,)).fetchone()
                if hit:
                    v=np.frombuffer(hit[0],dtype='<f4')
                    if v.size!=self.dim:raise RuntimeError('Cached vector dimension mismatch')
                    found[k]=v
                else:missing[k]=s
            work=list(missing.items())
            for i in range(0,len(work),self.batch):
                batch=work[i:i+self.batch];arr=self._encode([s for k,s in batch])
                self.stats['embedding_batches']+=1;self.stats['physical_embedding_texts']+=len(batch)
                self.db.executemany('INSERT OR REPLACE INTO vectors VALUES (?,?)',[(k,v.tobytes()) for (k,_),v in zip(batch,arr)])
                self.db.commit();found.update((k,v) for (k,_),v in zip(batch,arr))
            for k,v in found.items():
                self.cache[k]=v;self.cache.move_to_end(k)
            while len(self.cache)>16000:self.cache.popitem(last=False)
        return np.stack([found[k] for k in ks])
    def embed(self,text):return self.vectors([text])[0]
    def close(self):
        with self.lock:self.db.close()

def corpus_vectors(eps,encoder,path,corpus_hash):
    from storage import atomic
    from data import load,digest
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);meta=path.with_suffix('.json')
    expected={'corpus_sha256':corpus_hash,'encoder':encoder.meta,'n':len(eps)}
    if path.exists() and meta.exists():
        manifest=load(meta)
        if any(manifest.get(k)!=v for k,v in expected.items()) or manifest.get('sha256')!=digest(path):raise ValueError('Corpus embedding manifest mismatch')
        arr=np.load(path,allow_pickle=False)
    else:
        parts=[]
        for i in range(0,len(eps),256):
            parts.append(encoder.vectors([p['title']+'. '+p['text'] for p in eps[i:i+256]],document=True))
            if (i//256)%10==0:print(f'EMBED {i}/{len(eps)}',flush=True)
        arr=np.concatenate(parts)
        tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as f:np.save(f,arr,allow_pickle=False)
        tmp.replace(path);atomic(meta,{**expected,'sha256':digest(path)})
    if arr.shape!=(len(eps),encoder.dim) or not np.isfinite(arr).all() or not np.allclose(np.linalg.norm(arr,axis=1),1,atol=1e-3):
        raise ValueError('Non-normalized or misaligned corpus vectors')
    return arr

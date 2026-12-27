"""OpenAI-compatible vLLM client; no Ollama, no GPU allocation."""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
import hashlib, json, sqlite3, threading, time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse


def canonical(o):
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


class Client:
    def __init__(self, path, url, model, tokenizer, context=8192, revision='unspecified', mode='auto', timeout=180):
        u=urlparse(url)
        if u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost','::1') or u.path.rstrip('/')!='/v1':
            raise ValueError('Use a loopback http://127.0.0.1:PORT/v1 endpoint (SSH tunnel if remote)')
        self.url=url.rstrip('/'); self.model=model; self.tokenizer=tokenizer
        self.context=context; self.revision=revision; self.timeout=timeout
        self.lock=threading.RLock(); self.local=threading.local(); self.keylocks={}
        self.db=sqlite3.connect(path, timeout=60, check_same_thread=False)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS completions (key TEXT PRIMARY KEY, response TEXT NOT NULL)')
        self.db.commit()
        models=self.request('/models')['data']
        if model not in [m['id'] for m in models]:raise RuntimeError(f'Model {model!r} not served: {[m["id"] for m in models]}')
        self.model_info=next(m for m in models if m['id']==model)
        max_len=self.model_info.get('max_model_len')
        if max_len and context>max_len:raise ValueError(f'Context {context} exceeds server limit {max_len}')
        self.mode=self.probe() if mode=='auto' else mode

    def request(self, endpoint, body=None):
        data=canonical(body).encode('utf8') if body is not None else None
        for attempt in range(5):
            try:
                req=Request(self.url+endpoint,data=data,headers={'Content-Type':'application/json','Authorization':'Bearer none'})
                with urlopen(req,timeout=self.timeout) as r:return json.loads(r.read())
            except HTTPError as e:
                detail=e.read().decode('utf8','replace')[:1500]
                if e.code not in (408,429,500,502,503,504) or attempt==4:
                    raise RuntimeError(f'HTTP {e.code}: {detail}') from e
            except (TimeoutError,URLError) as e:
                if attempt==4:raise RuntimeError(f'vLLM unavailable: {e}') from e
            time.sleep(min(15,2**attempt))

    def format(self, messages, schema, mode):
        if not schema:return messages,{}
        if mode=='json_schema':
            return messages,{'response_format':{'type':'json_schema','json_schema':{'name':'structured','schema':schema}}}
        messages=[dict(m) for m in messages]
        messages[0]['content']+='\nReturn only JSON matching this schema: '+canonical(schema)
        return messages,({'response_format':{'type':'json_object'}} if mode=='json_object' else {})

    def count(self, messages):
        # Exact tokenizer for the stated Qwen model; reserve additional template margin.
        with self.lock:
            return len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True))

    def fits(self, messages, schema, output):
        msgs,_=self.format(messages,schema,self.mode)
        return self.count(msgs)+output+64<=self.context

    def payload(self,messages,schema,output,mode):
        msgs,kwargs=self.format(messages,schema,mode)
        if self.count(msgs)+output+64>self.context:raise ValueError('Prompt + output exceeds configured context; split the input')
        return dict(model=self.model,messages=msgs,temperature=0,max_tokens=output,**kwargs)

    def probe(self):
        schema={'type':'object','properties':{'ok':{'type':'boolean'}},'required':['ok'],'additionalProperties':False}
        msgs=[{'role':'system','content':'Return JSON only.'},{'role':'user','content':'Return {"ok":true}.'}]
        errors=[]
        for mode in ('json_schema','json_object','plain'):
            try:
                r=self.request('/chat/completions',self.payload(msgs,schema,64,mode))
                if json.loads(r['choices'][0]['message']['content'])=={'ok':True}:return mode
                errors.append(mode+': unexpected output')
            except (RuntimeError,ValueError,KeyError,IndexError) as e:errors.append(f'{mode}: {e}')
        raise RuntimeError(f'JSON capability probe failed: {errors}')

    @property
    def stats(self):
        if not hasattr(self.local,'stats'):self.local.stats=Counter()
        return self.local.stats

    @contextmanager
    def stage(self,name):
        previous=getattr(self.local,'stage','other');self.local.stage=name
        try:yield
        finally:self.local.stage=previous

    def chat(self,messages,fmt=None,num_predict=500):
        payload=self.payload(messages,fmt,num_predict,self.mode)
        key=hashlib.sha256(canonical([self.url,self.model_info.get('root'),self.revision,self.mode,payload]).encode()).hexdigest()
        with self.lock: gate=self.keylocks.setdefault(key,threading.Lock())
        with gate:
            with self.lock:row=self.db.execute('SELECT response FROM completions WHERE key=?',(key,)).fetchone()
            hit=row is not None
            if hit:r=json.loads(row[0])
            else:
                r=self.request('/chat/completions',payload)
                if r['choices'][0].get('finish_reason')=='length':
                    # Do not cache or interpret partial JSON as a decision.
                    larger=min(num_predict*2,self.context-self.count(payload['messages'])-64)
                    first_usage=r.get('usage')
                    if larger<=num_predict:raise RuntimeError('Output truncated; context cannot accommodate a retry')
                    payload=dict(payload,max_tokens=larger);r=self.request('/chat/completions',payload)
                    if r['choices'][0].get('finish_reason')=='length':
                        raise RuntimeError('Output truncated twice; inspect prompt/episode')
                    r['_retry_usage']=[first_usage]
                with self.lock:
                    self.db.execute('INSERT OR REPLACE INTO completions VALUES (?,?)',(key,canonical(r)));self.db.commit()
            for u in r.get('_retry_usage',[]):self.record({'usage':u or {}},hit)
            self.record(r,hit)
            return r['choices'][0]['message'].get('content') or ''

    def record(self,r,hit):
        usage=r.get('usage',{})
        if not all(k in usage for k in ('prompt_tokens','completion_tokens')):
            raise RuntimeError('vLLM did not return token usage; cannot measure cost')
        p,o=usage['prompt_tokens'],usage['completion_tokens']; stage=getattr(self.local,'stage','other')
        self.stats.update({'llm_calls':1,'prompt_tokens':p,'output_tokens':o,stage+'_calls':1,
                           stage+'_prompt_tokens':p,stage+'_output_tokens':o,'cache_hits':int(hit),
                           'physical_calls':int(not hit),'physical_prompt_tokens':p*int(not hit),'physical_output_tokens':o*int(not hit)})

    def close(self):
        with self.lock:self.db.close()

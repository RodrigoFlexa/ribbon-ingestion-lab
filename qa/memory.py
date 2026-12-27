"""Adapt immutable anchored memories to the frozen ORBIT search interface.

Disk IDs stay opaque; aliases are an access index, not identity assertions.
Values are episode-local anchors; unresolved references and descriptors do not
become global bridge candidates. No gold labels are used here.
"""
from collections import Counter,defaultdict
import re,bisect
from itertools import zip_longest
import numpy as np
from . import orbit_core as core
from .textnorm import norm
from ingestion import norm as literal_norm,base
from storage import journal
from data import load
from .stream import records

def validate_rows(eps,rows):
    if len(rows)!=len(eps) or [x['pid'] for x in rows]!=[x['id'] for x in eps]:
        raise ValueError('Incomplete or misordered memory: finish full ingestion first')

def adapt(eps,rows,nlp):
    passages=[];entities={};names=defaultdict(Counter);types=defaultdict(Counter)
    def add(eid,pid,s,typ,named):
        e=entities.setdefault(eid,{'name':s,'type':typ,'passages':set(),'aliases':set(),'local_only':not named})
        e['passages'].add(pid)
        if named:
            e['local_only']=False;e['aliases'].add(s);names[eid][s]+=1;types[eid][typ]+=1
    for p,row in zip_longest(eps,rows):
        if p is None or row is None or row['pid']!=p['id']:raise ValueError('Incomplete or misordered memory')
        doc=nlp.make_doc(p['text']);starts=[t.idx for t in doc];darts=[];lookup={m['mid']:m for m in row['mentions']}
        for m in row['mentions']:
            if m.get('annotation')=='rejected':continue
            role=m['role'];typ=m['type'];s=m['surface'];pid=p['id']
            # Ground offsets in the raw source. Do not infer an absent mention.
            if s!=(p['title'] if m['start']<0 else p['text'][m['start']:m['end']]):raise ValueError(f'Non-literal mention {m["mid"]}')
            if role=='entity':
                ids=list(dict.fromkeys(m['clusters']))
                if not ids:continue
                typ=typ if typ in ('PER','LOC','ORG','WORK','DATE','NUM') else 'MISC'
                for eid in ids:add(eid,pid,s,typ,True)
            elif role=='reference':
                target=lookup.get(m.get('ref'))
                if not target or target.get('annotation')=='rejected' or target['role']!='entity':continue
                ids=[e for e in m['clusters'] if e in target['clusters']]
                if not ids:continue
                typ=target['type'] if target['type'] in ('PER','LOC','ORG','WORK') else 'MISC'
                for eid in ids:add(eid,pid,target['surface'],typ,True)
            elif role=='value':
                ids=[f'local:{pid}:{m["start"]}:{m["end"]}'];typ=typ if typ in ('DATE','NUM') else 'MISC'
                add(ids[0],pid,s,typ,False)
            else:continue
            pos=0 if m['start']<0 else max(1,bisect.bisect_right(starts,m['start']))
            darts.append({'e':ids[0],'es':ids,'pos':pos,'type':typ,'kind':m['kind'],'mid':m['mid'],'surface':s})
        passages.append(dict(id=p['id'],title=p['title'],text=p['text'],darts=sorted(darts,key=lambda x:(x['pos'],x['e'])),
                             lower_tokens=['<t>']+[t.text.lower() for t in doc]))
    for e,v in entities.items():
        # Prefer a complete observed name over initials, short aliases or pronouns.
        if names[e]:
            v['name']=max(names[e],key=lambda s:(len(literal_norm(s).split())>1,names[e][s],len(s),s))
            v['type']=types[e].most_common(1)[0][0]
        v['passages']=sorted(v['passages']);v['aliases']=sorted(v['aliases'])
    return dict(passages=passages,entities=entities)

class Memory(core.Memory):
    def __init__(self,raw,emb,identity_mode='hard',legacy=False):
        self.P=[dict(p) for p in raw['passages']];self.E=raw['entities'];self.emb=np.asarray(emb,dtype=np.float32)
        if len(self.P)!=len(self.emb) or any(p['id']!=i for i,p in enumerate(self.P)):raise ValueError('Embedding/corpus alignment')
        self.norm=norm;self.identity_mode=identity_mode;self.legacy=legacy
        self.disk={e:list(v['passages']) for e,v in self.E.items()};self.pos=[];self.tok_index=defaultdict(set)
        self.aliases=defaultdict(set)
        for e,v in self.E.items():
            if v.get('local_only'):continue
            vs=[e] if legacy else [v['name'],*v.get('aliases',[])]
            for s in vs:
                for a in (norm(s),base(s)):
                    if a and len(a)>2 and not a.isdigit():self.aliases[a].add(e)
        self.const_ids={e for e in self.E if len(e)>2 and not e.isdigit()} if legacy else set(self.aliases)
        for i,p in enumerate(self.P):
            d=defaultdict(list)
            for dt in p['darts']:
                for x in dt.get('es',[dt['e']]):
                    if x not in self.E:raise ValueError('Unknown dart disk')
                    d[x].append(dt['pos'])
            self.pos.append(d)
            p['tok']=p.get('lower_tokens') or ['<t>']+core.tokenize(p['text'])
            p['ntok']=core.tokenize(p['title'])+['|']+core.tokenize(p['text'])
            for t in set(p['ntok']):self.tok_index[t].add(i)

    def constants_in(self,text):
        if self.legacy:
            return super().constants_in(text)
        ts=norm(text).split();matched=[];found=set()
        for l in range(min(12,len(ts)),0,-1):
            for i in range(len(ts)-l+1):
                key=' '.join(ts[i:i+l])
                if key not in self.aliases or any(' '+key+' ' in ' '+x+' ' for x in matched):continue
                if l==1 and (key in core.STOP or len(key)<4):continue
                matched.append(key);found.update(self.aliases[key])
        return sorted(found)

    def orbit(self,e,string_expand=False):
        if e.startswith('str:'):return self.string_orbit(e[4:])
        out=set(self.disk.get(e,[]))
        if self.identity_mode=='lexical' and string_expand and not self.E.get(e,{}).get('local_only'):
            out|=self.string_orbit(self.name(e))
        return out

    def positions(self,pid,e):
        if e in self.pos[pid]:return self.pos[pid][e]
        if self.identity_mode=='hard' and not e.startswith('str:'):return []
        return super().positions(pid,e)

    def resolve_binding(self,pid,answer,proposed):
        a=norm(answer)
        if not a:return proposed
        exact=set()
        for dt in self.P[pid]['darts']:
            for eid in dt.get('es',[dt['e']]):
                e=self.E[eid]
                names=[dt.get('surface',''),e['name'],*e.get('aliases',[])]
                if any(norm(s)==a for s in names if s):exact.add(eid)
        if proposed in exact:return proposed
        if len(exact)==1:return next(iter(exact))
        return 'str:'+answer

def load_arm(root,ds,method,eps,nlp,emb,mode):
    directory=root/ds/method
    if method=='legacy' and (directory/'raw_memory.json').exists():
        raw=load(directory/'raw_memory.json')
    else:
        raw=adapt(eps,records(directory/'episodes.jsonl'),nlp)
    if [(p['id'],p['title'],p['text']) for p in raw['passages']]!=[(p['id'],p['title'],p['text']) for p in eps]:
        raise ValueError('Source corpus differs from full memory')
    return Memory(raw,emb,mode,legacy=method=='legacy')

class Scorer(core.Scorer):
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw);self.pool=set();self.pool_calls=0
    def dense(self,qv,k):
        return [int(x) for x in np.argsort(-(self.m.emb@qv),kind='stable')[:max(0,k)]]
    def first_pool(self,qv,consts):
        ids=super().first_pool(qv,consts);self.pool.update(ids);self.pool_calls+=1;return ids
    def hop_pool(self,u,qv):
        ids=super().hop_pool(u,qv);self.pool.update(ids);self.pool_calls+=1;return ids

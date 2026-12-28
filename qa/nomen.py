"""NOMEN: evidence-bound nominal resolution, flat or Ribbon-backed.

Only a discriminative embedder, reranker and optional extractive pointer enter
this module. All bindings have literal PID/character offsets. No answer API.
The mention+CE binding alternative is explicitly distinct from the historical
pilot's DistilBERT-SQuAD pointer; it can run without downloading weights.
"""
from dataclasses import dataclass
from collections import defaultdict, Counter
import re
import math
import numpy as np
from .nomen_norm import norm
from . import nomen_parse as parser
from .orbit_planfree import Lexical, GENERIC_ENTITY, STOP, ROLE_TYPES, TYPE_WORDS

TOK = re.compile(r"\w+(?:[-']\w+)*", re.UNICODE)
BAD_TYPES = {'CARDINAL','ORDINAL','PERCENT','MONEY','QUANTITY','TIME','DATE','NUM'}
METHODS = ('rag_dense','rag_ce','hybrid_ce','ribbon_static','nomen_flat',
           'nomen_ribbon','nomen_no_reduce','nomen_append','nomen_flat_seed')

@dataclass(frozen=True)
class Ref:
    id: int

@dataclass(frozen=True)
class Slot:
    id: int
    raw: str
    template: tuple
    head: str
    deps: tuple

@dataclass(frozen=True)
class Program:
    slots: tuple
    terminal: tuple
    supported: bool = True
    reason: str = ''

@dataclass(frozen=True)
class Occurrence:
    pid: int
    start: int
    end: int
    surface: str
    label: str
    keys: tuple

@dataclass(frozen=True)
class Binding:
    slot: int
    occurrence: Occurrence
    query: str
    relevance: float
    span_score: float

@dataclass(frozen=True)
class State:
    bindings: tuple = ()
    score: float = 0.

    @property
    def map(self): return {b.slot:b.occurrence.surface for b in self.bindings}

    @property
    def witnesses(self): return tuple(dict.fromkeys(b.occurrence.pid for b in self.bindings))


def compile_template(raw, children, names):
    """Non-crossing longest exact span matches in the source template; never
    substitute against rendered names. Multiple matches for one child are
    ambiguous (could be different references), so fail closed to static RAG.
    """
    used=[]
    for slot in sorted(children, key=lambda s:(-len(s.raw),s.id)):
        found=[(m.start(),m.end()) for m in re.finditer(r'(?<!\w)'+re.escape(slot.raw)+r'(?!\w)',raw,flags=re.I)]
        found=[(a,b) for a,b in found if not any(a<y and x<b for x,y,_ in used)]
        if len(found)>1: raise ValueError('ambiguous repeated reference')
        if found: used.append((*found[0],slot.id))
    result=[]; pos=0
    for a,b,i in sorted(used):
        if a>pos: result.append(parser.show(raw[pos:a],names))
        result.append(Ref(i));pos=b
    if pos<len(raw): result.append(parser.show(raw[pos:],names))
    return tuple(result)


def compile_question(q, gazetteer):
    # Two coordinated works with a relative-clause comparison have parallel
    # referents, not one description swallowing the comparative predicate.
    m = re.fullmatch(r'Which (?:film|movie|book|novel|song|album|work) has the (\w+) who was (born|born first|born earlier|born later|born last|born earliest|born latest),\s*(.+?)\s+or\s+(.+?)\?', q.strip(), re.I)
    if m and m[1].lower() in {'director','author','writer','composer','singer','producer','creator','screenwriter','performer','actor','actress'}:
        role=m[1].lower(); slots=tuple(Slot(i,'the '+role+' of '+name,('the '+role+' of '+name,),role,()) for i,name in enumerate((m[3],m[4])))
        return Program(slots,tuple(('When was ',Ref(i),' born?') for i in range(2)),True,'parallel_birth_comparison')
    names, steps, finals=parser.program(q,gazetteer)
    slots=[]
    try:
        for i,s in enumerate(steps):
            raw=s['text']; t=compile_template(raw,slots,names)
            slots.append(Slot(i,raw,t,s['head'],tuple(x.id for x in t if isinstance(x,Ref))))
        terminal=[]
        for f in finals:
            if f[0]=='plain': raw=f[1]; possible=slots
            else:
                # The pilot produced a per-comparison branch in f[3]. Bind its
                # own slot only; never globally replace the other branch.
                raw=f[3]; possible=[slots[f[4]]] if f[4]<len(slots) else []
            t=compile_template(raw,possible,names)
            terminal.append(t)
        reachable={x.id for t in terminal for x in t if isinstance(x,Ref)}
        for s in reversed(slots):
            if s.id in reachable: reachable.update(s.deps)
        if len(reachable)!=len(slots): raise ValueError('unrealized reference')
        if not terminal or len(terminal)>2 or len(slots)>6: raise ValueError('unsupported structure')
        return Program(tuple(slots),tuple(terminal))
    except ValueError as exc:
        return Program((),((q,),),False,str(exc))


def render(template,bindings,slots,mode='reduce'):
    if mode not in ('reduce','none','append'): raise ValueError(mode)
    out=[]; extra=[]
    for x in template:
        if isinstance(x,Ref):
            if x.id not in bindings: raise ValueError('unready reference')
            if mode=='reduce': out.append(bindings[x.id])
            else:
                # Render every embedded description as original surface, not
                # the placeholder string of the pilot parser.
                out.append(render(slots[x.id].template,bindings,slots,'none'))
                if mode=='append': extra.append(bindings[x.id])
        else: out.append(x)
    return ''.join(out)+(' '+ ' '.join(extra) if extra else '')


def order(scores, k, ids=None):
    ids=np.arange(len(scores)) if ids is None else np.array(sorted(set(ids)),dtype=int)
    if len(ids)>k:
        ix=np.argpartition(-scores[ids],k-1)[:k];ids=ids[ix]
    return sorted((int(i) for i in ids),key=lambda i:(-float(scores[i]),i))[:k]


def ls(x):
    # Same monotone log-sigmoid transform as the pilot; energy, not calibrated P.
    return float(-np.logaddexp(0.,-(float(x)-3.)/2.))


class Memory:
    """Legacy Ribbon identities are hypotheses; every bound surface is verified
    in the original title+body. The flat arm never accesses disks for retrieval.
    """
    def __init__(self, raw, eps, emb):
        self.P=eps;self.E=raw['entities'];self.emb=emb
        self.old=raw['passages'];self.text=[p['title']+'. '+p['text'] for p in eps]
        if len(emb)!=len(eps) or len(self.old)!=len(eps) or any((p['title'],p['text'])!=(r['title'],r['text']) for p,r in zip(eps,self.old)):
            raise ValueError('memory/corpus mismatch')
        self.gazetteer=defaultdict(set)
        self.disks={e:tuple(int(p) for p in v['passages']) for e,v in self.E.items()}
        for e,v in self.E.items():
            for x in (e,v['name'],*v.get('aliases',[])):
                n=norm(x)
                if n and len(n)>1: self.gazetteer[n].add(e)
        self.occ_cache={}

    def anchors(self,q):
        ms=list(TOK.finditer(q)); result=[]; covered=set()
        for n in range(min(12,len(ms)),0,-1):
            for i in range(len(ms)-n+1):
                ix=set(range(i,i+n));s=q[ms[i].start():ms[i+n-1].end()];key=norm(s)
                if ix&covered or key not in self.gazetteer: continue
                if n==1 and (key in STOP or key in GENERIC_ENTITY or len(key)<3 or not s[:1].isupper()):continue
                covered|=ix;result.append(s)
        return result

    def disk_pool(self,names):
        ds=set()
        for n in names:
            for key in self.gazetteer.get(norm(n),()): ds.update(self.disks[key])
        return ds

    def occurrences(self,pid):
        if pid in self.occ_cache:return self.occ_cache[pid]
        txt=self.text[pid]; title=self.P[pid]['title']; seen={}
        def add(a,b,label):
            s=txt[a:b]; k=norm(s)
            if len(k)<2 or k.isdigit() or k in STOP or k in GENERIC_ENTITY or label in BAD_TYPES:return
            if not s.strip():return
            keys=tuple(sorted(self.gazetteer.get(k,())))
            seen.setdefault((a,b),Occurrence(pid,a,b,s,label,keys))
        add(0,len(title),'TITLE')
        # Same literal NER inventory in both arms. Old darts have token positions
        # but not char offsets; canonical names are matched back to actual text.
        with parser.nlp.select_pipes(enable=['tok2vec','ner']): doc=parser.nlp(txt)
        for e in doc.ents:add(e.start_char,e.end_char,e.label_)
        for d in self.old[pid]['darts']:
            if d['type'] in BAD_TYPES:continue
            e=self.E.get(d['e'],{});name=e.get('name','')
            if len(name)<2:continue
            for m in re.finditer(r'(?<!\w)'+re.escape(name)+r'(?!\w)',txt,flags=re.I):add(m.start(),m.end(),d['type'])
        out=tuple(sorted(seen.values(),key=lambda o:(o.start,-o.end,o.surface)))
        # Prefer longest literal mention when nested at the same point.
        out=tuple(o for o in out if not any(z.start<=o.start and z.end>=o.end and (z.start,z.end)!=(o.start,o.end) for z in out))
        self.occ_cache[pid]=out;return out


class Search:
    def __init__(self,mem,embedder,ranker,pool=12,beam=3,refs=6,point_passages=5,span_cap=6,pointer=None):
        self.mem=mem;self.embedder=embedder;self.ranker=ranker;self.pool=pool;self.beam=beam
        self.refs=refs;self.point_passages=point_passages;self.span_cap=span_cap;self.pointer=pointer
        self.lexical=Lexical(mem);self.stats=Counter();self.cache={}

    def start(self): self.stats.clear();self.cache.clear()

    def dense(self,q,k):
        self.stats['dense_queries']+=1
        return order(self.mem.emb@self.embedder.embed(q),k)

    def rank(self,q,mode='flat',names=()):
        key=(q,mode,tuple(sorted(set(names))))
        self.stats['rank_requests']+=1
        if key in self.cache:return self.cache[key]
        self.stats['dense_queries']+=1
        ds=self.mem.emb@self.embedder.embed(q);base=order(ds,self.pool)
        if mode=='ribbon':
            ids=order(ds,self.pool//2,self.mem.disk_pool(names)) if names else []
            # Fixed candidate budget, with room for both global and disk.
            ids=list(dict.fromkeys(ids+base))[:self.pool]
        elif mode=='hybrid':
            lscores=self.lexical.scores(q);lex=order(lscores,self.pool//2)
            ids=list(dict.fromkeys(lex+base))[:self.pool]
        else:ids=base
        self.stats['ce_pairs']+=len(ids)
        raw=self.ranker.score([(q,self.mem.text[p]) for p in ids])
        out=sorted([(p,ls(v)) for p,v in zip(ids,raw)],key=lambda x:(-x[1],x[0]));self.cache[key]=out
        return out

    def window(self,o,query,names):
        txt=self.mem.text[o.pid];hits=[]
        for n in names:
            hits.extend((m.start(),m.end()) for m in re.finditer(re.escape(n),txt,re.I))
        # Actual contiguous source window; if the anchor is remote use the
        # surrounding passage rather than demanding adjacency as proof.
        a=max(0,o.start-170);b=min(len(txt),o.end+170)
        if hits:
            h=min(hits,key=lambda x:min(abs(x[1]-o.start),abs(x[0]-o.end)))
            if max(o.end,h[1])-min(o.start,h[0])<=440:a=max(0,min(a,h[0]-45));b=min(len(txt),max(b,h[1]+45))
            elif h[1]<o.start-170 or h[0]>o.end+170:return txt
        return txt[a:b]

    def shortlist(self,pid,query,names,head):
        txt=self.mem.text[pid];occ=self.mem.occurrences(pid);used={norm(n) for n in names}
        # Soft preference from role and types only for bounded shortlist; not
        # a hard one-type rejection. Every usable surface stays literal.
        expected=ROLE_TYPES.get(head,TYPE_WORDS.get(head,()))
        aliases={'PERSON':'PER','GPE':'LOC','FAC':'LOC','WORK_OF_ART':'WORK','NORP':'MISC'}
        qwords=set(norm(query).split())-STOP-set(w for n in names for w in norm(n).split())
        anchor_pos=[m.start() for n in names for m in re.finditer(re.escape(n),txt,re.I)]
        def score(o):
            w=txt[max(0,o.start-110):min(len(txt),o.end+110)]
            overlap=len(qwords & set(norm(w).split()))/max(1,len(qwords))
            dist=min((abs(o.start-i) for i in anchor_pos),default=120)
            typ=aliases.get(o.label,o.label); compat=.15 if typ in expected else 0.
            return overlap + .35/(1+dist/80)+compat + (.035 if o.label!='TITLE' else 0.)
        cand=[o for o in occ if norm(o.surface) not in used and norm(o.surface) not in qwords]
        cand=sorted(cand,key=lambda o:(-score(o),o.start,o.end));unique={}
        for o in cand:unique.setdefault(norm(o.surface),o)
        return list(unique.values())[:self.span_cap]

    def bind(self,slot,q,ranks,names,ribbon):
        pairs=[];candidates=[];passages=ranks[:self.point_passages]
        if self.pointer is not None:
            for (pid,rho),spans in zip(passages,self.pointer.spans(q,[self.mem.text[p] for p,_ in passages])):
                for start,end,logp in spans:
                    surface=self.mem.text[pid][start:end]
                    if not norm(surface) or norm(surface) in {norm(n) for n in names}:continue
                    o=Occurrence(pid,start,end,surface,'SPAN',tuple(sorted(self.mem.gazetteer.get(norm(surface),()))))
                    candidates.append((o,rho,max(logp,-6.)))
            self.stats['span_pairs']+=len(passages)
        else:
            for pid,rho in passages:
                for o in self.shortlist(pid,q,names,slot.head):
                    context=self.window(o,q,names) if ribbon else self.mem.text[pid]
                    pairs.append((q,o.surface+'. '+context));candidates.append((o,rho,None))
            self.stats['span_ce_pairs']+=len(pairs)
            candidates=[(o,rho,ls(s)) for (o,rho,_),s in zip(candidates,self.ranker.score(pairs))]
        bindings=[];seen=set()
        for o,rho,sp in sorted(candidates,key=lambda z:(-(z[1]+.5*z[2]),z[0].pid,z[0].start)):
            if self.mem.text[o.pid][o.start:o.end]!=o.surface:raise AssertionError('nonliteral binding')
            # Distinct surfaces diversify the beam; do not claim identity equality.
            nk=norm(o.surface)
            if nk in seen:continue
            seen.add(nk);bindings.append(Binding(slot.id,o,q,rho,sp))
            if len(bindings)>=self.refs:break
        return bindings

    def pack(self,required,lists,k):
        res=list(dict.fromkeys(required))
        if len(res)>k:raise AssertionError('witness budget exceeded')
        for idx in range(max((len(x) for x in lists),default=0)):
            for l in lists:
                if idx<len(l) and l[idx][0] not in res:res.append(l[idx][0])
                if len(res)>=k:return res[:k]
        return res

    def retrieve(self,q,method,k=5):
        self.start()
        anchors=self.mem.anchors(q)
        if method=='rag_dense':return self.dense(q,k),{'status':'STATIC','cost':dict(self.stats)}
        if method in ('rag_ce','hybrid_ce','ribbon_static'):
            mode={'rag_ce':'flat','hybrid_ce':'hybrid','ribbon_static':'ribbon'}[method]
            ids=[p for p,_ in self.rank(q,mode,anchors)[:k]]
            return ids,{'status':'STATIC','cost':dict(self.stats)}
        ribbon=method=='nomen_ribbon';mode='ribbon' if ribbon else 'flat'
        rendering='none' if method=='nomen_no_reduce' else 'append' if method=='nomen_append' else 'reduce'
        pg=compile_question(q,self.mem.gazetteer);static=lambda:self.rank(q,'flat',anchors)
        info={'status':'NO_SLOTS','slots':[dict(id=s.id,description=parser.show(s.raw,{}),deps=s.deps,head=s.head) for s in pg.slots],
              'compile_supported':pg.supported,'compile_reason':pg.reason,'binding_mode':'qa_pointer' if self.pointer else 'literal_mentions_ce', 'ribbon':ribbon}
        if not pg.slots:
            r=static();ids=[p for p,_ in r[:k]]
            # Optional seed expansion is a separately named control.
            if method=='nomen_flat_seed' and r:
                fake=Slot(0,q,(q,),'',());bs=self.bind(fake,q,r,anchors,False)
                if bs:
                    b=bs[0];fin=self.rank(b.occurrence.surface+'. '+q);ids=self.pack([b.occurrence.pid], [fin,r],k);info['seed']=b.occurrence.surface
            info['cost']=dict(self.stats);return ids,info
        F=[State()];saved=[];counts=[]
        for s in pg.slots:
            proposed=[]
            for st in F:
                if any(i not in st.map for i in s.deps):continue
                u=render(s.template,st.map,pg.slots,rendering)
                ns=list(dict.fromkeys(self.mem.anchors(u)+[v for v in st.map.values() if v.casefold() in u.casefold()]))
                ranks=self.rank(u,mode,ns)
                for b in self.bind(s,u,ranks,ns,ribbon):
                    child=State(st.bindings+(b,),st.score+b.relevance+.5*b.span_score)
                    if len(child.witnesses)<=k:proposed.append(child)
            if not proposed:break
            F=sorted(proposed,key=lambda st:(-st.score,tuple((b.occurrence.pid,b.occurrence.start) for b in st.bindings)))[:self.beam]
            saved.extend(F);counts.append(len(proposed))
        # Terminal relevance selects complete derivations, not an invented answer.
        final=[]
        import itertools
        for st in F:
            if len(st.bindings)!=len(pg.slots):continue
            qs=[render(t,st.map,pg.slots,rendering) for t in pg.terminal]
            ranks=[self.rank(u,mode,self.mem.anchors(u)+[v for v in st.map.values() if v.casefold() in u.casefold()]) for u in qs]
            for zs in itertools.product(*(r[:5] for r in ranks)):
                required=tuple(dict.fromkeys(st.witnesses+tuple(x[0] for x in zs)))
                if len(required)<=k:final.append((st.score+sum(x[1] for x in zs),required,st,qs,ranks))
        if final:
            score,required,winner,qs,ranks=max(final,key=lambda x:x[0]);info.update(status='RESOLVED',score=score,terminals=qs)
            ids=self.pack(required,[*ranks,static()],k)
        else:
            winner=max(saved,key=lambda st:(len(st.bindings),st.score),default=State());info['status']='PARTIAL' if winner.bindings else 'FALLBACK'
            ids=self.pack(winner.witnesses,[static()],k)
        info['witnesses']=[dict(slot=b.slot,pid=b.occurrence.pid,start=b.occurrence.start,end=b.occurrence.end,surface=b.occurrence.surface,
                                 query=b.query,rho=b.relevance,span_score=b.span_score,keys=b.occurrence.keys) for b in winner.bindings]
        info['frontier_sizes']=counts;info['cost']=dict(self.stats)
        return ids,info

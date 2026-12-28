"""ORBIT local v2: lexical+dense anchors, multi-type hints, semantic reflection.

All state and feedback are query-local; gold decomposition and support labels
are never used by the planner, scorer or verifier.
"""
from collections import Counter, defaultdict
from dataclasses import replace
import math
import re

import numpy as np

from .compat import core, locate, norm
from .orbit_local import TypedRibbon, LocalEngine, config as v1_config
from .orbit_next import Edge, Witness, ranked_ids, _dist, serialize_witness

TYPES = ('PER','LOC','ORG','WORK','DATE','NUM','MISC')
TYPE_MAP = {'PERSON':'PER','LOCATION':'LOC','PLACE':'LOC','GPE':'LOC','ORGANIZATION':'ORG',
            'ORGANISATION':'ORG','ARTWORK':'WORK','TIME':'DATE','NUMBER':'NUM','EVENT':'MISC',
            'OTHER':'MISC','UNKNOWN':'ANY'}


def type_list(raw):
    if isinstance(raw,str): raw=[raw]
    if not isinstance(raw,list): return ['ANY']
    ts=[]
    for t in raw:
        if not isinstance(t,str):continue
        t=TYPE_MAP.get(t.upper().strip(),t.upper().strip())
        if t in (*TYPES,'ANY') and t not in ts:ts.append(t)
    return ['ANY'] if not ts or 'ANY' in ts else ts


PLAN_SYS = '''Decompose the original multi-hop question into atomic Wikipedia questions in dependency order.
Return JSON {"steps":[{"q":"...", "types":["PER","LOC"]}]} only.
Use #1, #2 etc to refer to EARLIER answers; never refer to the current or a later step.
Each step should require ONE fact from ONE paragraph. Do not answer the question yourself.
IMPORTANT: preserve EVERY named entity, relation, date constraint and comparison in the original question across the steps. Never turn a precise question about a named event, organization or treaty into a generic question. Resolve all nested relations separately, including independent branches that converge in the final step. For a comparison, retrieve the two values separately.
Types are allowable answer categories, NOT a prediction of a single label. Use any subset of PER (person), LOC (place/country), ORG (organization), WORK (title), DATE (time), NUM (number), MISC (event/other), ANY (unrestricted). Use more than one when the expected answer can have multiple types. A country is LOC. A historical period may be DATE or MISC. Do not invent intermediate facts or names.'''
SHOTS = [
    ('Who is the mayor of the city that hosts the Blue Lantern Festival in the country where the Glass Finch originated?',
     [{'q':'In which country did the Glass Finch originate?','types':['LOC']},
      {'q':'Which city in #1 hosts the Blue Lantern Festival?','types':['LOC']},
      {'q':'Who is the mayor of #2?','types':['PER']}]),
    ('After the event that caused a tea shortage, which country recovered the province granted to the Kingdom of Alder in the Treaty of Greybridge?',
     [{'q':'Which event caused a tea shortage?','types':['DATE','MISC']},
      {'q':'Which province was granted to the Kingdom of Alder in the Treaty of Greybridge?','types':['LOC']},
      {'q':'Which country recovered #2 after #1?','types':['LOC','ORG']}]),
    ('Who was the lead singer of the band formed in the capital of the country of birth of the composer of Silver Rain?',
     [{'q':'Who composed Silver Rain?','types':['PER']},
      {'q':'In which country was #1 born?','types':['LOC']},
      {'q':'What is the capital of #2?','types':['LOC']},
      {'q':'Which band was formed in #3?','types':['ORG','WORK']},
      {'q':'Who was the lead singer of #4?','types':['PER']}]),
]


def important_names(question,mem):
    """Non-gold conservative anchor audit; use actual named text, not guessed facts."""
    # Consecutive capitalized words, allowing title/function-word connectors.
    pattern=r'\b[A-Z][\w’\'-]*(?:(?:\s+(?:of|the|and|in|on|for|de|van|von|to|a))?\s+[A-Z][\w’\'-]*)*\b'
    skip={'who','what','which','where','when','how','after','before','during','in','the','a','an','is','was','did'}
    found=[]
    for m in re.finditer(pattern,question):
        s=m.group();tokens=s.split()
        if tokens[0].lower() in skip:
            tokens=tokens[1:];s=' '.join(tokens)
        if not s or norm(s) in skip:continue
        # Single words must be indexed names or genuinely internal capitalized
        # words; first-word common interrogatives are excluded above.
        if len(s)>2:found.append(s)
    return list(dict.fromkeys(found))


def parse_plan(raw,question):
    errors=[];plan=[]
    steps=raw.get('steps') if isinstance(raw,dict) else None
    if not isinstance(steps,list) or not 1<=len(steps)<=7:return [],['invalid step count']
    for j,s in enumerate(steps):
        if not isinstance(s,dict) or not isinstance(s.get('q'),str) or not s['q'].strip():
            return [],[f'empty step {j+1}']
        q=s['q'].strip();deps=sorted({int(x)-1 for x in re.findall(r'#(\d+)',q)})
        if any(d<0 or d>=j for d in deps):return [],[f'forward/self reference in step {j+1}']
        ts=type_list(s.get('types',s.get('type')))
        # A historical EVENT is genuinely different from a calendar DATE;
        # the legacy memory labels both events and unknowns as MISC.
        if 'DATE' in ts and re.search(r'\b(event|period|war|era|conflict)\b',q,re.I) and 'MISC' not in ts:ts.append('MISC')
        plan.append(dict(q=q,deps=deps,type=ts[0] if ts[0] in core.TYPE_OK else 'ANY',types=ts))
    return plan,errors


def make_plan(api,question,mem):
    names=important_names(question,mem)
    msgs=[{'role':'system','content':PLAN_SYS}]
    import json
    for q,steps in SHOTS:
        msgs.extend([{'role':'user','content':q},{'role':'assistant','content':json.dumps({'steps':steps})}])
    msgs.append({'role':'user','content':question})
    raws=[];issues=[];plan=[]
    for attempt in range(2):
        raw=api.obj(msgs,500,'plan');raws.append(raw)
        candidate,err=parse_plan(raw,question)
        combined=norm(' '.join(s['q'] for s in candidate))
        missing=[n for n in names if norm(n) not in combined]
        # Preserve a valid first plan if the repair is malformed or loses more
        # anchored constraints. Raw attempts are recorded for reproducibility.
        if candidate and (not plan or len(missing)<=len([n for n in names if norm(n) not in norm(' '.join(s['q'] for s in plan))])):
            plan=candidate
        issues.append({'attempt':attempt+1,'errors':err,'missing_names':missing})
        if not err and not missing:break
        if attempt==0:
            msgs.extend([{'role':'assistant','content':json.dumps(raw)},
                {'role':'user','content':f'Revise the plan for the ORIGINAL question: {question}\n'
                 f'Problems: {err}; omitted named anchors: {missing}. Preserve exact named anchors in the appropriate atomic question. '
                 'Use only backward # references, break nested relations into steps, and return the full corrected JSON.'}])
            if not api.fits(msgs,500):break
    if not plan:
        fallback=core.guess_type(question);plan=[dict(q=question,deps=[],type=fallback,types=[fallback])]
    return plan,dict(raw_attempts=raws,audit=issues)


def stem(t):
    # Lightweight inflection normalization, deliberately no semantic lexicon.
    t=t.casefold()
    if len(t)>5 and t.endswith('ies'):return t[:-3]+'y'
    if len(t)>5 and t.endswith('ing'):return t[:-3].rstrip('e')
    if len(t)>4 and t.endswith('ed'):return t[:-2].rstrip('e')
    if len(t)>4 and t.endswith('s'):return t[:-1]
    return t


class MultiRibbon(TypedRibbon):
    def __init__(self,mem):
        super().__init__(mem)
        self.lex=defaultdict(set);self.tokens=[]
        for p in mem.P:
            ts={stem(t) for t in core.tokenize(p['title']+' '+p['text']) if len(t)>2 and t not in core.STOP}
            self.tokens.append(ts)
            for t in ts:self.lex[t].add(p['id'])
        self.idf={t:math.log(1+len(mem.P)/(1+len(ps))) for t,ps in self.lex.items()}

    def lexical(self,q):
        terms={stem(t) for t in core.tokenize(q) if len(t)>2 and t not in core.STOP}
        scores=defaultdict(float);den=sum(self.idf.get(t,math.log(1+len(self.mem.P))) for t in terms)
        for t in terms:
            for pid in self.lex.get(t,()):scores[pid]+=self.idf[t]/max(den,1e-9)
        return scores

    def multi_weight(self,a,expected,mode,floor=.20):
        if mode=='none' or 'ANY' in expected:return 1.
        allowed=set(expected[:1] if mode=='single' else expected)
        if mode=='single':return 1. if a.typ in allowed else floor
        # Soft distribution: local tag plus weak disk-style prior. MISC is
        # retained as allowed OTHER/EVENT, or a neutral uncertainty when unknown.
        counts=self.types[a.entity];tot=sum(counts.values())+len(TYPES)
        prior={t:(counts[t]+1)/tot for t in TYPES}
        if a.typ=='MISC':
            # MISC is both unknown and a valid legacy category; keep the
            # empirical uncertainty broad, with extra mass on MISC.
            dist={t:.65*prior[t]+.35*float(t=='MISC') for t in TYPES}
        else:dist={t:.65*float(t==a.typ)+.35*prior[t] for t in TYPES}
        return floor+(1-floor)*sum(dist[t] for t in allowed)


def semantic_key(e):
    # Same named input in same source episode + same candidate episode and
    # output; repeated token offsets are not different relational hypotheses.
    return (e.step,e.pid,tuple((a.entity,a.pid) for a in e.inputs),e.output.entity if e.output else None)


class Engine(LocalEngine):
    def __init__(self,index,vectors,cfg,mode='multi'):
        super().__init__(index,vectors,cfg);self.type_mode=mode;self.denied=set();self.lexcache={}

    def _pool(self,step,inputs,cos,consts):
        ids=set(super()._pool(step,inputs,cos,consts))
        q=self.filled(step,inputs);lex=self.lexcache.setdefault(q,self.idx.lexical(q))
        extra=sorted(lex,key=lambda p:(-(.55*lex[p]+.45*float(cos[p])),p))[:12]
        ids.update(extra);self.pool.update(extra)
        return sorted(ids)

    def _raw_edges(self,j,step,inputs,terminal,cos,query):
        cfg,idx,mem=self.cfg,self.idx,self.mem
        consts=mem.constants_in(re.sub(r'#\d+',' ',step['q']))
        excluded=set(consts)|{alias for a in inputs for alias in a.aliases}
        name_tokens={stem(t) for c in consts for t in core.tokenize(mem.name(c))}
        name_tokens|={stem(t) for a in inputs for t in core.tokenize(idx.name(a))}
        cues={stem(t) for t in core.tokenize(re.sub(r'#\d+',' ',step['q'])) if len(t)>2 and t not in core.STOP}-name_tokens
        # Missing meaningful cues are a small cost, not a hard filter; rare
        # terms in a subquestion carry more weight. Search semantics remain dense.
        cue_idf={t:idx.idf.get(t,math.log(1+len(mem.P))) for t in cues}
        denom=sum(cue_idf.values())
        lex=self.lexcache.setdefault(query,idx.lexical(query));edges={}
        for pid in self._pool(step,inputs,cos,consts):
            p=mem.P[pid];groups=[idx.mentions(pid,a) for a in inputs]
            positions=[idx.positions(pid,a) for a in inputs]
            rootpos=[pos for c in consts for pos in mem.positions(pid,c)]
            cuepos=[i for i,t in enumerate(p['tok']) if stem(t) in cues]
            coverage=sum(v for t,v in cue_idf.items() if t in idx.tokens[pid])/denom if denom else 1.
            rel=cfg.beta*(float(cos[pid])-1.)+1.8*(lex.get(pid,0.)-1.)
            outputs=[None] if terminal else [a for a in idx.anchors[pid] if not set(a.aliases)&excluded]
            for out in outputs:
                target=[out.pos] if out is not None else cuepos
                tau=-1.0*(1.-coverage);sigma=0.
                for src,matches,pos in zip(inputs,groups,positions):
                    if matches:
                        # Soften type/context competition: exact lexical names
                        # remain cheap even when local tags or topics disagree.
                        sigma+=max(.45*idx.identity_potential(src,a,cfg)-(.03*_dist([a.pos],target) if target else 0.) for a in matches)
                    elif pos:sigma+=math.log(.85)-(.03*_dist(pos,target) if target else 0.)
                    else:sigma+=math.log(.40)
                if consts:
                    if rootpos and target:tau-=.03*_dist(rootpos,target)
                    elif not rootpos:sigma+=math.log(.65)
                if out is not None:
                    # Restore the weak missing-cue penalty; the v1 made missing
                    # cues free, favoring unrelated passages without the relation.
                    tau-=.045*_dist([out.pos],cuepos)
                    tw=idx.multi_weight(out,step.get('types',[step['type']]),self.type_mode,cfg.type_floor)
                    typ=math.log(tw)
                else:typ=0.
                parts=(('relevance',rel),('tau',tau),('type',typ),('sigma',sigma))
                edge=Edge(j,pid,inputs,out,query,sum(v for _,v in parts),parts)
                key=semantic_key(edge)
                if key not in edges or edge.score>edges[key].score:edges[key]=edge
        self.stats['edges_scored']+=len(edges)
        return sorted(edges.values(),key=lambda e:(-e.score,repr(e.key)))

    def _shortlist(self,edges,n):
        return super()._shortlist((e for e in edges if semantic_key(e) not in self.denied),n)

    def _trim(self,states,plan,width,suffix=None):
        uniq={}
        for w in states:
            key=tuple(semantic_key(e) for e in w.edges)
            if key not in uniq or w.score>uniq[key].score:uniq[key]=w
        self.stats['duplicate_states_removed']+=len(states)-len(uniq)
        return super()._trim(list(uniq.values()),plan,width,suffix)

    def search(self,plan,meet=False,feedback=None):
        # Feedback must apply to all token-offset realizations of one claim.
        # Populate raw edge keys as new hypotheses are scored inside _pass.
        self.semantic_feedback=feedback or {}
        return super().search(plan,meet,SemanticFeedback(self.semantic_feedback))


class SemanticFeedback(dict):
    def __bool__(self):return bool(self.mapping)
    def __init__(self,mapping):self.mapping=mapping
    def get(self,key,default=0.):
        j,pid,inputs,out=key
        return self.mapping.get((j,pid,tuple((e,p) for e,p,_ in inputs),out[0] if out else None),default)


def v2_config(beam=16,k=5):
    return replace(v1_config(beam,k),histories=2,per_source=24,max_witnesses=40,
                   dense_first=25,dense_hop=8,sigma_adaptive=False,beta=16.)


def check_verdict(raw,edge,index):
    p=index.mem.P[edge.pid];quote=str(raw.get('quote') or '').strip();answer=str(raw.get('answer') or '').strip()
    state=raw.get('status');reason=raw.get('reason');span=locate(p,quote)
    if state=='supported':
        if not span or not locate(p,answer) or not locate({'text':quote,'title':''},answer):state='unknown'
        elif edge.output:
            allowed={norm(index.mem.name(a)) for a in edge.output.aliases}|{norm(a) for a in edge.output.aliases}
            if norm(answer) not in allowed:state='unknown'
        # A local quote must contain a non-trivial relation/subject signal, or
        # explicitly use the title subject. This is a conservative guard, not
        # a semantic proof: paraphrases may remain unknown.
        if state=='supported':
            qterms={stem(t) for t in core.tokenize(edge.query) if len(t)>2 and t not in core.STOP}
            aterms={stem(t) for t in core.tokenize(answer)}
            evterms={stem(t) for t in core.tokenize(quote+' '+p['title'])}
            if qterms-aterms and not (qterms-aterms)&evterms:state='unknown'
    elif state=='contradicted':
        if not span or reason not in ('wrong_relation','different_entity','wrong_answer'):state='unknown'
    elif state!='unsupported':state='unknown'
    return dict(status=state,reason=reason,quote=quote if span else '',span=span,
                answer=answer if state=='supported' else '')


def reflect(engine,plan,verify,budget):
    initial=engine.search(plan);current=initial;feedback={};verdicts={};trace=[]
    for _ in range(budget):
        if not current or len(current[0].edges)!=len(plan):break
        # Follow the leading path first; after inspecting it, consider a
        # genuinely different complete path rather than duplicate dards.
        edge=next((e for w in current[:4] if len(w.edges)==len(plan) for e in w.edges if semantic_key(e) not in verdicts),None)
        if not edge:break
        key=semantic_key(edge);v=check_verdict(verify(edge),edge,engine.idx);verdicts[key]=v
        state=v['status']
        if state=='contradicted':engine.denied.add(key)
        else:feedback[key]={'supported':.6,'unsupported':-1.5,'unknown':-.5}.get(state,-.5)
        trace.append(dict(step=edge.step,pid=edge.pid,key=key,query=edge.query,proposed=engine.idx.name(edge.output) if edge.output else None,**v))
        current=engine.search(plan,feedback=feedback)
    chosen=current[0] if current else None
    certified=bool(chosen and len(chosen.edges)==len(plan) and all(verdicts.get(semantic_key(e),{}).get('status')=='supported' for e in chosen.edges))
    return current,dict(initial=[serialize_witness(w,engine.mem) for w in initial[:3]],selected=[serialize_witness(w,engine.mem) for w in current[:3]],
        trace=trace,fully_certified=certified,blocked_count=len(engine.denied),pool=sorted(engine.pool),stats=dict(engine.stats))

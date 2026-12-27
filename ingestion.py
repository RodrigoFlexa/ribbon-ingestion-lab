"""Reference-preserving ingestion; no questions or gold reach these algorithms."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
import re
import unicodedata
import numpy as np

PRONOUNS = set('he she his her him hers they their them it its we our you your i me my'.split())
GENERIC = set('the a an first second third one two three four five year years day days month months father mother husband wife spouse son daughter brother sister city state country university school company film song album group team president king queen director writer person people place world thing language'.split())
TYPE_MAP = {'PERSON':'PER','ORG':'ORG','GPE':'LOC','LOC':'LOC','FAC':'LOC','WORK_OF_ART':'WORK',
            'PRODUCT':'WORK','EVENT':'EVENT','LAW':'LAW','LANGUAGE':'LANGUAGE','NORP':'ATTR',
            'DATE':'DATE','TIME':'DATE','CARDINAL':'NUM','ORDINAL':'NUM','QUANTITY':'NUM','MONEY':'NUM','PERCENT':'NUM'}
TYPES = {'PER','ORG','LOC','WORK','EVENT','LAW','LANGUAGE','OTHER','DATE','NUM','ATTR','REF','DESC'}
NON_ENTITY = {'DATE','NUM','ATTR','REF','DESC'}


def norm(s):
    s = ''.join(c for c in unicodedata.normalize('NFKD', str(s)) if not unicodedata.combining(c))
    return ' '.join(re.findall(r'\w+',s.casefold()))


def base(s):
    return norm(re.sub(r'\([^)]*\)\s*$', '', s))


def qualifier(s):
    m = re.search(r'\(([^)]+)\)\s*$',s)
    return norm(m[1]) if m else ''


def role(typ, surface):
    if typ == 'REF' or norm(surface) in PRONOUNS: return 'reference'
    if typ in {'DATE','NUM'}: return 'value'
    if typ in {'ATTR','DESC'} or norm(surface) in GENERIC: return 'descriptor'
    return 'entity'


def compatible(a,b):
    return a == b or 'OTHER' in (a,b)


def context(title, text, start, end):
    if start < 0: return ('Title: '+title+'\n'+text[:620]).strip()
    # Source-local evidence, not a generated biography. Keep surrounding sentences
    # where possible, with a bounded character budget and explicit mention markers.
    lo=max(0,start-260); hi=min(len(text),end+260)
    l=text.rfind('. ',lo,start); r=text.find('. ',end,hi)
    if l>=0: lo=l+2
    if r>=0: hi=r+1
    return 'Title: '+title+'\n'+text[lo:start]+' [MENTION] '+text[start:end]+' [/MENTION] '+text[end:hi]


def mention(pid,title,text,start,end,typ,kind,group=None,surface=None):
    s=title if start<0 else text[start:end]
    if surface is not None and surface!=s: raise ValueError('Non-grounded span')
    return {'mid':f'{pid}:{start}:{end}', 'pid':pid,'start':start,'end':end,'surface':s,
            'type':typ,'role':role(typ,s),'kind':kind,'group':group,
            'context':context(title,text,start,end),'clusters':[],'candidates':[],'ref':None}


def title_usable(s):
    n=norm(s)
    return bool(n) and n not in GENERIC and not re.match(r'^(list of|history of|timeline of|index of|outline of)\b',n)


def name_score(a,b,typ='OTHER'):
    """Candidate-blocking/compatibility heuristic; fuzzy matching never proves identity."""
    na,nb=norm(a),norm(b)
    if not na or not nb: return 0.
    if na==nb: return 1.
    aa,bb=base(a),base(b)
    if aa==bb: return .91
    x,y=aa.split(),bb.split()
    if typ in ('PER','OTHER') and len(x)>=2 and len(y)>=2 and x[-1]==y[-1]:
        if x[0]==y[0] or (min(len(x[0]),len(y[0]))==1 and x[0][0]==y[0][0]):
            # Same first/last with an omitted middle name, or compatible initials.
            u,v=x[1:-1],y[1:-1]
            if not u or not v or (len(u)==len(v) and all(i==j or (min(len(i),len(j))==1 and i[0]==j[0]) for i,j in zip(u,v))):
                return .87
    # Initialism is useful for candidates, never an unconditional identity match.
    if len(x)>1 and ''.join(z[0] for z in x)==nb or len(y)>1 and ''.join(z[0] for z in y)==na:
        return .78
    if len(x)==1 and len(y)>1 and x[0]==y[-1] or len(y)==1 and len(x)>1 and y[0]==x[-1]:
        return .50
    return 0.


def block_keys(s):
    a=base(s).split(); keys={norm(s),base(s)}
    if len(a)>1:
        keys|={a[-1], ''.join(w[0] for w in a), a[0][0]+' '+a[-1]}
    return {x for x in keys if x and x not in GENERIC and x not in PRONOUNS}


class RuleExtractor:
    def __init__(self,nlp,episodes):
        self.nlp=nlp
        # Full titles and unqualified title surfaces are lexical candidates,
        # not aliases bound to an entity in advance.
        self.gaz=defaultdict(set)
        for p in episodes:
            if title_usable(p['title']):
                for v in (norm(p['title']),base(p['title'])):
                    if len(v)>=4 and v not in GENERIC: self.gaz[v].add(p['title'])
        self.max_tokens=min(9,max(map(lambda x:len(x.split()),self.gaz),default=1))

    def extract(self,p):
        pid,title,text=p['id'],p['title'],p['text']; doc=self.nlp(text)
        found={}; used=set(); types=[]
        for ent in doc.ents:
            typ=TYPE_MAP.get(ent.label_,'OTHER'); m=mention(pid,title,text,ent.start_char,ent.end_char,typ,'ner')
            if not norm(m['surface']): continue
            found[(m['start'],m['end'])]=m; used.update(range(ent.start,ent.end))
            if base(title)==norm(ent.text): types.append(typ)
        # Greedy longest title-surface match, no linking based on partial title aliases.
        for i,tok in enumerate(doc):
            if i in used or not tok.text[:1].isupper(): continue
            for length in range(min(self.max_tokens,len(doc)-i),0,-1):
                sp=doc[i:i+length]
                if any(j in used for j in range(i,i+length)): continue
                n=norm(sp.text)
                if n in self.gaz:
                    m=mention(pid,title,text,sp.start_char,sp.end_char,'OTHER','gaz')
                    found[(m['start'],m['end'])]=m; used.update(range(i,i+length)); break
        if title_usable(title):
            t=Counter(types).most_common(1)[0][0] if types else 'OTHER'
            found[(-1,-1)]=mention(pid,title,text,-1,-1,t,'title')
        # Pronouns are local annotations; resolve only unique compatible explicit
        # antecedent in the same/previous sentence, never automatically to title.
        ordered=sorted(found.values(),key=lambda m:m['start'])
        for tok in doc:
            if tok.lower_ not in PRONOUNS or tok.dep_ not in ('nsubj','nsubjpass','poss','dobj','pobj','obj'): continue
            if any(m['start']<=tok.idx<m['end'] for m in ordered): continue
            m=mention(pid,title,text,tok.idx,tok.idx+len(tok.text),'REF','reference')
            if tok.lower_ in {'he','she','him','her','his','hers'}:
                cand=[a for a in ordered if a['role']=='entity' and a['type']=='PER' and 0<=a['start']<tok.idx and tok.idx-a['end']<=230
                      and len(re.findall(r'[.!?]\s',text[a['end']:tok.idx]))<=1]
            elif tok.lower_ in {'it','its'}:
                cand=[a for a in ordered if a['role']=='entity' and a['type'] in ('ORG','WORK','LOC','EVENT') and 0<=a['start']<tok.idx and tok.idx-a['end']<=180
                      and len(re.findall(r'[.!?]\s',text[a['end']:tok.idx]))<=1]
            else: cand=[]
            unique={norm(a['surface']) for a in cand}
            if len(unique)==1: m['ref']=cand[-1]['mid']
            found[(m['start'],m['end'])]=m
        return sorted(found.values(),key=lambda m:(m['start'],m['end'])), {}


EXTRACT_SCHEMA = {'type':'object','properties':{'m':{'type':'array','items':{
    'type':'object','properties':{'s':{'type':'string'},'o':{'type':'integer','minimum':0},
    't':{'type':'string','enum':sorted(TYPES)},'g':{'type':'string'}},
    'required':['s','o','t','g'],'additionalProperties':False}}},'required':['m'],'additionalProperties':False}
EXTRACT_PROMPT = '''Perform named entity recognition and local coreference on ONE episode. Extract short exact text spans, NOT whole sentences, clauses, biographies, explanations or summaries. Each row is an individual occurrence. Fields: s = literal name or annotation as printed; o = occurrence NUMBER OF THIS EXACT STRING in the body (first occurrence of each different string is 1; not row number); t = type; g = local identity group ID (a,b,c,...). Use the same group for aliases and pronouns only when they refer to the same entity. Distinct entities need distinct IDs. Types: PER, ORG, LOC, WORK, EVENT, LAW, LANGUAGE, OTHER (specific named referent), DATE, NUM, ATTR (nationality), DESC (role), REF (pronoun or definite reference). DATE/NUM/ATTR/DESC and unresolved REF have g="". Include named occurrences in body, even repeated. Optionally use o=0 for exact full title identifying an entity; never use 0 for body. Never invent names. Example (only demonstrate the format):
Title: Riverside Observatory
Body: Mira Hall joined Riverside Observatory in 2011. She met Leo Park. Hall left in 2019.
{"m":[{"s":"Riverside Observatory","o":0,"t":"ORG","g":"a"},{"s":"Mira Hall","o":1,"t":"PER","g":"b"},{"s":"Riverside Observatory","o":1,"t":"ORG","g":"a"},{"s":"2011","o":1,"t":"DATE","g":""},{"s":"She","o":1,"t":"REF","g":"b"},{"s":"Leo Park","o":1,"t":"PER","g":"c"},{"s":"Hall","o":2,"t":"PER","g":"b"},{"s":"2019","o":1,"t":"DATE","g":""}]}
Now extract ONLY from the given episode. Return JSON matching the schema.'''


def chunks(text,limit=2600):
    start=0
    while start<len(text):
        end=min(len(text),start+limit)
        if end<len(text):
            cut=max(text.rfind('. ',start+limit//2,end),text.rfind('\n',start+limit//2,end))
            if cut>start: end=cut+1
            else:
                cut=text.rfind(' ',start+limit//2,end)
                if cut>start: end=cut+1
        yield start,text[start:end]; start=end
    if not text: yield 0,''


def parse_llm(p,offset,body,raw,chunk_no):
    found={}; invalid=0
    try: rows=json.loads(raw).get('m',[])
    except (ValueError,AttributeError): return [],1
    if not isinstance(rows,list): return [],1
    for row in rows:
        if isinstance(row,dict): s,occ,typ,g=(row.get(k) for k in ('s','o','t','g'))
        elif isinstance(row,list) and len(row)==4: s,occ,typ,g=row
        else: invalid+=1; continue
        if not isinstance(s,str) or not s.strip() or type(occ) is not int or not isinstance(typ,str) or typ not in TYPES or not isinstance(g,str): invalid+=1; continue
        if occ==0 and s==p['title'] and chunk_no==0 and title_usable(s) and typ not in NON_ENTITY:
            a,b=-1,-1
        elif occ>0:
            pattern=(r'(?<!\w)' if s[0].isalnum() else '')+re.escape(s)+(r'(?!\w)' if s[-1].isalnum() else '')
            matches=list(re.finditer(pattern,body,re.I))
            if len(matches)<occ: invalid+=1; continue
            a,b=matches[occ-1].span(); a+=offset; b+=offset
        else: invalid+=1; continue
        m=mention(p['id'],p['title'],p['text'],a,b,typ,'llm',f'{chunk_no}:{g}' if g else None)
        if (a,b) in found: invalid+=1; continue
        found[(a,b)]=m
    return sorted(found.values(),key=lambda m:(m['start'],m['end'])),invalid


def llm_extract(p,api):
    out=[]; invalid=0; failures=0
    for j,(off,body) in enumerate(chunks(p['text'])):
        with api.stage('extract'):
            raw=api.chat([{'role':'system','content':EXTRACT_PROMPT}, {'role':'user','content':f'Title: {p["title"]}\nBody:\n{body}'}],fmt=EXTRACT_SCHEMA,num_predict=1800)
        ms,bad=parse_llm(p,off,body,raw,j)
        out.extend(ms); invalid+=bad; failures+=not bool(ms)
    bygroup=defaultdict(list)
    for m in out:
        if m['group'] and m['role']=='entity': bygroup[m['group']].append(m)
    for m in out:
        if m['role']=='reference' and m['group'] and bygroup[m['group']]: m['ref']=bygroup[m['group']][0]['mid']
    return sorted(out,key=lambda m:(m['start'],m['end'])), {'invalid_spans':invalid,'empty_chunks':failures}


def groups(ms, llm=False):
    """Named anchors only; never group values or pronouns as global identities."""
    out=[]
    for m in ms:
        if m['role']!='entity': continue
        matches=[]
        for g in out:
            if not all(compatible(m['type'],a['type']) for a in g): continue
            if llm and m['group'] and any(m['group']==a['group'] for a in g): matches.append(g)
            elif not llm and any(norm(m['surface'])==norm(a['surface']) for a in g): matches.append(g)
            elif not llm and any(a['start']<0 and name_score(a['surface'],m['surface'],m['type'])>=.87 for a in g): matches.append(g)
        if len(matches)==1: matches[0].append(m)
        else: out.append([m])
    return out


LINK_SCHEMA = {'type':'object','properties':{'decisions':{'type':'array','items':{'type':'object',
    'properties':{'g':{'type':'string'},'id':{'type':'string'}},'required':['g','id'],'additionalProperties':False}}},
    'required':['decisions'],'additionalProperties':False}
LINK_PROMPT = '''Resolve identity ONLY from these observed mention contexts. For each input g, decide whether it denotes exactly the same referent as one candidate id. Similar names, occupations, roles or topics alone do not establish identity. Different titled works, places, disambiguators, or incompatible biographies may be distinct. A context can discuss different aspects of the same referent. Return NEW if clearly different from candidates; UNCERTAIN if evidence insufficient; otherwise return exactly one supplied id. Never create facts or candidate IDs. JSON only: {"decisions":[{"g":"0","id":"UNCERTAIN"}]}. Copy each input g exactly; produce one decision per group. Decide each group independently.'''


@dataclass
class Entity:
    id: str
    names: set = field(default_factory=set)
    types: set = field(default_factory=set)
    titles: set = field(default_factory=set)
    examples: list = field(default_factory=list)
    vectors: list = field(default_factory=list)


class Registry:
    def __init__(self):
        self.entities={}; self.index=defaultdict(set)

    def add(self,ms,eid,vec=None):
        e=self.entities.setdefault(eid,Entity(eid))
        for m in ms:
            e.names.add(m['surface']); e.types.add(m['type'])
            if m['start']<0:e.titles.add(m['surface'])
            for k in block_keys(m['surface']): self.index[k].add(eid)
            if len(e.examples)<8 and m['context'] not in e.examples: e.examples.append(m['context'])
        if vec is not None and len(e.vectors)<8: e.vectors.append(vec)

    def candidates(self,g,vec=None):
        ids=set().union(*(self.index[k] for m in g for k in block_keys(m['surface'])))
        result=[]
        for eid in sorted(ids):
            e=self.entities[eid]; t={m['type'] for m in g}
            if not any(compatible(a,b) for a in t for b in e.types): continue
            # Two explicit, differently qualified document titles are never
            # fused via their bare surface. A bare mention can be ambiguous.
            gt={m['surface'] for m in g if m['start']<0}
            if any(base(x)==base(y) and qualifier(x) and qualifier(y) and qualifier(x)!=qualifier(y) for x in gt for y in e.titles): continue
            ns=max(name_score(m['surface'],n,m['type']) for m in g for n in e.names)
            if ns<.50:continue
            cs=max((float(vec@v) for v in e.vectors),default=None) if vec is not None else None
            combined=.55*ns+.45*cs if cs is not None else ns
            result.append({'id':eid,'name':ns,'context':cs,'score':combined})
        return sorted(result,key=lambda c:(-c['score'],c['id']))[:5]


def rule_decision(g,c):
    if not c:return 'NEW'
    # Exact multi-token surfaces or exact full title; do not join surname-only
    # references globally, and do not force a choice among competing names.
    exact=[x for x in c if x['name']==1.]
    if len(exact)==1 and len([x for x in c if x['name']>=.91])==1 and any(len(norm(m['surface']).split())>=2 or m['start']<0 for m in g): return exact[0]['id']
    return 'UNCERTAIN'


def neural_decision(g,c):
    if not c:return 'NEW'
    top=c[0]; margin=top['score']-(c[1]['score'] if len(c)>1 else 0.)
    if top['context'] is not None and top['name']>=.78 and top['context']>=.68 and top['score']>=.75 and margin>=.05: return top['id']
    return 'UNCERTAIN'


def llm_decisions(api,registry,pending):
    result={}; bad=0
    # Keep prompt bounded; each candidate contains at most two raw contexts.
    for start in range(0,len(pending),4):
        batch=pending[start:start+4]
        inp=[{'g':key,'mentions':[{'surface':m['surface'],'type':m['type'],'context':m['context'][:500]} for m in g[:2]],
              'candidates':[{'id':c['id'],'names':sorted(registry.entities[c['id']].names)[:5],
                             'examples':[s[:320] for s in registry.entities[c['id']].examples[:2]]} for c in cs[:3]]} for key,g,cs in batch]
        # Compact long batches rather than silently exceed the 4096 context.
        if len(json.dumps(inp,ensure_ascii=False))>8700 and len(batch)>1:
            for one in batch:
                ans,err=llm_decisions(api,registry,[one]); result.update(ans); bad+=err
            continue
        with api.stage('link'):
            raw=api.chat([{'role':'system','content':LINK_PROMPT},{'role':'user','content':json.dumps(inp,ensure_ascii=False)}],fmt=LINK_SCHEMA,num_predict=300)
        try: rows=json.loads(raw).get('decisions',[])
        except (ValueError,AttributeError): rows=[]
        allowed={k:{'NEW','UNCERTAIN'}|{c['id'] for c in cs[:3]} for k,g,cs in batch}
        for row in rows if isinstance(rows,list) else []:
            if isinstance(row,dict):row=[row.get('g'),row.get('id')]
            if isinstance(row,list) and len(row)==2 and isinstance(row[0],str) and isinstance(row[1],str) and row[0] in allowed and row[1] in allowed[row[0]] and row[0] not in result: result[row[0]]=row[1]
            else: bad+=1
        for k in allowed:
            if k not in result: result[k]='UNCERTAIN'; bad+=1
    return result,bad


def integrate(ms,registry,mode,api=None,llm_groups=False):
    gs=groups(ms,llm_groups); vecs=[None]*len(gs)
    neural=mode in ('neural','hybrid')
    if neural and gs:
        vecs=api.vectors([g[0]['context'] for g in gs],document=True)
    pending=[]; choices={}; csmap={}; stats=Counter()
    # Candidate lists use only prior episodes. New groups in this episode were
    # consolidated by local grouping; no future observations/gold are provided.
    for i,(g,v) in enumerate(zip(gs,vecs)):
        cs=registry.candidates(g,v); k=str(i); csmap[k]=cs
        d=rule_decision(g,cs) if mode=='rule' else neural_decision(g,cs) if neural else ('NEW' if not cs else 'UNCERTAIN')
        if cs and (mode=='llm' or (mode=='hybrid' and d=='UNCERTAIN')):pending.append((k,g,cs))
        else:choices[k]=d
    if pending:
        r,bad=llm_decisions(api,registry,pending);choices.update(r);stats['llm_groups']=len(pending);stats['invalid_decisions']=bad
    for i,(g,v) in enumerate(zip(gs,vecs)):
        k=str(i); decision=choices[k]
        eid=decision if decision not in ('NEW','UNCERTAIN') else 'e:'+g[0]['mid']
        # UNCERTAIN creates a scoped provisional identity, NOT a global merge.
        # It is not placed in the global candidate registry, preventing noisy
        # transitive identity links. Local references may still use it.
        for m in g:
            m['clusters']=[eid];m['candidates']=csmap[k];m['decision']=decision
        stats[decision if decision in ('NEW','UNCERTAIN') else 'LINK']+=1
        if decision!='UNCERTAIN': registry.add(g,eid,v)
    lookup={m['mid']:m for m in ms}
    for m in ms:
        if m['role']=='reference' and m['ref'] in lookup: m['clusters']=list(lookup[m['ref']]['clusters'])
    return dict(stats)


def replay(rows,registry,api=None,neural=False,llm_groups=False):
    """Restore exactly the committed registry after interruption."""
    for row in rows:
        gs=groups(row['mentions'],llm_groups)
        vecs=api.vectors([g[0]['context'] for g in gs],document=True) if neural and gs else [None]*len(gs)
        for g,v in zip(gs,vecs):
            if g[0].get('decision')!='UNCERTAIN' and g[0]['clusters']: registry.add(g,g[0]['clusters'][0],v)

"""Adapted from the local NOMEN pilot parser; deterministic syntax, no LLM."""
import re,sys
from .nomen_norm import norm
import spacy
nlp=spacy.load('en_core_web_sm')
WH={'who','whom','what','which','where','when','whose','how','why'}
SM=set('of the a an and in on at for to de la von van der & le du'.split())
def anchors(doc,cards):
    """maximal spans that name a card in memory; else capitalised runs"""
    n=len(doc);sp=[]
    i=0
    while i<n:
        hit=None
        for j in range(min(n,i+14),i,-1):
            t=doc[i:j]
            if t[0].is_punct or t[-1].is_punct and t[-1].text not in(')','!','?','.') : continue
            if t[-1].text in("'s","’s","'","’"): continue
            if j==n and t[-1].is_punct: continue
            s=t.text;caps=[x for x in t if x.text[:1].isupper() or x.text[:1].isdigit()]
            if not caps or t[0].lower_ in WH or (t[0].lower_ in SM and t[0].i!=0 and t[0].text.islower()): continue
            if i==0 and j==1 and t[0].pos_ not in('PROPN',): continue
            if all(x.is_stop or x.pos_ in('AUX','VERB','ADP') for x in t): continue
            if norm(s) in cards and not (len(t)==1 and (t[0].pos_ in('VERB','AUX','ADP','DET','ADV'))): hit=j;break
        if hit is None:
            j=i
            if doc[i].text[:1].isupper() and doc[i].lower_ not in WH and not doc[i].is_stop and (i>0 or doc[i].pos_=='PROPN'):
                while j<n and (doc[j].text[:1].isupper() or (doc[j].lower_ in SM and j+1<n and doc[j+1].text[:1].isupper() and doc[j].lower_ not in('and','in','on','at','for','to'))): j+=1
                hit=j
        if hit and hit>i: sp.append((i,hit));i=hit
        else:i+=1
    return sp
def analyse(q,cards):
    q=q.strip();doc=nlp(q);A=anchors(doc,cards)
    if A: # retokenise anchors as single proper nouns so the parser sees atoms
        w=[];k=0;m={}
        t2=[]
        for a,b in A:
            t2+= [(x.text,None) for x in doc[k:a]]; t2.append((doc[a:b].text,1)); k=b
        t2+=[(x.text,None) for x in doc[k:]]
        names={};s='';off=[]
        for t,f in t2:
            if f:
                nm='Name'+chr(65+len(names));names[nm]=t;t=nm
            s+=(' ' if s and not re.match(r"^([?.,!;:)]|'s|’s|n't)$",t) else '')+t
        d=nlp(s)
    else:
        names={};d=doc
    return d,names
def show(span_text,names):
    for k in sorted(names,key=len,reverse=True): span_text=re.sub(k+r'\b',lambda m:names[k],span_text)
    return span_text
def descriptions(d,names):
    """NP constituents that properly dominate a name: definite descriptions, innermost first"""
    nm=[t for t in d if t.text in names];out={}
    for t in d:
        if t.pos_ not in('NOUN','PROPN','PRON') or t.text in names: continue
        if t.lower_ in WH or t.pos_=='PRON': continue
        st=sorted(t.subtree,key=lambda x:x.i);
        if t.dep_ in('conj',): pass
        a,b=st[0].i,st[-1].i+1
        while b>a and d[b-1].is_punct:b-=1
        rel=any(x.lower_ in('that','which','who','where','whom','whose','when') or x.dep_ in('relcl',) for x in d[a:b])
        while b>a+1 and (d[b-1].is_punct or (not rel and d[b-1].text not in names and d[b-1].pos_ in('VERB','ADP','ADV','AUX','CCONJ'))): b-=1
        inside=[x for x in nm if a<=x.i<b]
        if not inside: continue
        if a==0 and d[a].lower_ in WH and b-a>=len(d)-1: continue
        # modifiers like "film NameA" / "the singer NameA" are appositive labels, not descriptions
        if len(inside)==1 and not any(x.pos_ in('VERB','ADP','PART') or x.dep_ in('poss','relcl','acl') for x in d[a:b] if x.text not in names) and not any(x.dep_=='poss' for x in d[a:b]): continue
        out[(a,b)]=t
    return sorted(((a,b,h) for (a,b),h in out.items()),key=lambda z:z[1]-z[0])
LIGHT=set('death birth burial origin name date place part beginning end time year day number amount location position age type kind form rest member result meaning'.split())
EVENT=set('death birth burial origin formation release publication headquarters part parts creation disgrace average'.split())
STOPQ=set("what which who whom whose where when how many much is was were are did do does the a an of in on at to for and or by from that be been it its has have had name".split())
def content(s): return [w for w in re.findall(r"\w+",s.lower()) if w not in STOPQ]
def program(q,cards):
    """compile a question into resolution steps. returns names, steps[{text,head}], finals[text]; steps are innermost first"""
    q=' '.join(q.replace('’',"'").replace(' ?','?').split())
    D,N=analyse(q,cards);full=D.text;ds=descriptions(D,N);nm=[t for t in D if t.text in N]
    # right-branching fallback for names the parser left outside any description
    cov={t.i for a,b,h in ds for t in nm if a<=t.i<b}
    for t in nm:
        if t.i in cov: continue
        a=None
        for i in range(t.i-1,-1,-1):
            if D[i].text in N or D[i].is_punct: break
            if D[i].lower_=='the' and i+1<t.i and any(x.pos_ in('ADP','VERB') for x in D[i:t.i]): 
                h=next((x for x in D[i+1:t.i] if x.pos_=='NOUN'),None)
                if h is not None: ds.append((i,t.i+1,h))
        if t.i+1<len(D) and D[t.i+1].text=="'s":
            j=t.i+2
            while j<len(D) and D[j].pos_ in('ADJ','NOUN','PROPN') : j+=1
            if j>t.i+2 and D[j-1].pos_=='NOUN': ds.append((t.i,j,D[j-1]))
    # right-branching closure: 'the N prep [D]' is itself a description even if the parser attached it elsewhere
    grow=list(ds)
    while grow:
        a,b,h=grow.pop()
        if a>=2 and D[a-1].pos_=='ADP':
            i=a-2
            while i>=0 and D[i].pos_ in('NOUN','ADJ','ADP','PROPN','DET') and D[i].lower_!='the' and D[i].text not in N: i-=1
            if i>=0 and D[i].lower_=='the' and D[i+1:a-1].text:
                hh=next((x for x in D[i+1:a-1] if x.pos_=='NOUN'),None)
                if hh is not None and not any(z[0]==i and z[1]==b for z in ds): ds.append((i,b,hh));grow.append((i,b,hh))
    # coordination of names
    co=None
    for x,y in zip(nm,nm[1:]):
        mid=[k.lower_ for k in D[x.i+1:y.i]]
        if mid and set(mid)<={'or','and',',','film','the','films','movie','song','band'} and ({'or','and'}&set(mid)): co=(x,y)
    ds=sorted(set(ds),key=lambda z:z[1]-z[0]);keep=[]
    for a,b,h in ds:
        if h.lower_ in EVENT: continue
        if D[a].lower_ in WH or (D[a].lower_ in('in','of','from') and a+1<len(D) and D[a+1].lower_ in WH): continue
        if h.lower_ in('season','year','day','date','time','month','century','decade','name','number','meaning','role','amount','population','control') : continue
        if D[a].lower_ in('a','an') : continue
        rest=full[:D[a].idx]+' '+(full[D[b].idx:] if b<len(D) else '')
        if not co and len(content(rest))==0: continue
        if any(a<c<b<e or c<a<e<b for c,e,_ in keep): continue
        if any((a,b)==(c,e) for c,e,_ in keep): continue
        keep.append((a,b,h))
    steps=[];finals=[]
    if co and not any(D[i].lower_=='or' for i in range(co[0].i,co[1].i)):
        low=[t.lower_ for t in D];hd=[k[2] for k in keep if k[0]<=co[0].i and k[1]>=co[1].i]
        if not({'both','same','either','first','earlier','later','older','younger','longer','common','more'}&set(low) and not hd) and not any(h.tag_=='NNS' for h in hd): co=None
    if co:
        x,y=co;ct=D[x.i:y.i+1].text;inn=[k for k in keep if k[0]<=x.i and k[1]>y.i] or [k for k in keep if k[0]<=x.i<k[1] or k[0]<=y.i<k[1]]
        REL=set('director performer composer author writer singer producer founder creator screenwriter artist editor publisher lyricist husband wife father mother'.split())
        imp=next((t for t in D if t.lemma_.lower() in REL and t.i<x.i and any(c.lower_=='the' for c in D[max(0,t.i-2):t.i])),None) if not inn else None
        for z in(x,y):
            if imp is not None:
                steps.append(dict(text='the '+imp.lemma_.lower()+' of '+z.text,head=imp.lemma_.lower(),k=len(steps)))
                finals.append(('pred',full.replace(ct,z.text).replace(z.text,'').strip(' ,?')+', '+z.text,z.text,full.replace(ct,z.text),len(steps)-1));continue
            base=full.replace(ct,z.text)
            if inn:
                a,b,h=inn[0];t=D[a:b].text;t=t.replace(ct,z.text) if ct in t else t.replace(x.text,z.text)
                steps.append(dict(text=t,head=h.lemma_.lower(),k=len(steps)));finals.append(('pred',t,z.text,base,len(steps)-1))
            else: finals.append(('plain',base))
    else:
        for a,b,h in keep: steps.append(dict(text=D[a:b].text,head=h.lemma_.lower(),k=len(steps)))
        finals.append(('plain',full))
    return N,steps,finals

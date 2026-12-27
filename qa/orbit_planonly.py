from __future__ import annotations
import math,re
import numpy as np
from dataclasses import dataclass
from .compat import core,norm,locate,context,CFG
NER_MAP={"PERSON":"PER","NORP":"MISC","ORG":"ORG","GPE":"LOC","LOC":"LOC","FAC":"LOC",
         "DATE":"DATE","TIME":"DATE","CARDINAL":"NUM","QUANTITY":"NUM","ORDINAL":"NUM",
         "PERCENT":"NUM","MONEY":"NUM","WORK_OF_ART":"WORK","EVENT":"MISC","PRODUCT":"WORK"}

NUMBER=r"(?:\d[\d,]*(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)"

UNITS=r"(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?|centur(?:y|ies)|decades?)"

MOD=r"(?:(?:about|around|approximately|nearly|over|more than|less than|at least)\s+)?"

DURATION=re.compile(r"\b"+MOD+NUMBER+r"(?:\s+(?:hundred|thousand|million))?\s+"+UNITS+r"\b",re.I)

COUNTS=re.compile(r"\b("+NUMBER+r")(?:\s+times?)?\b",re.I)

YEAR=re.compile(r"\b(?:1[0-9]{3}|20[0-9]{2}|21[0-9]{2})\b")

MONTH_YEAR=re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+(?:\d{1,2},?\s+)?\d{4}\b",re.I)

@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int
    kind: str
    source: str
    token: int

def answer_kind(st, q):
    s=q.lower()
    if re.search(r"\bhow (long|old)\b|\bhow many (years|months|days)\b",s):
        return "DUR" if "how long" in s else "NUM"
    if re.search(r"\b(what|which|in what) year\b",s):
        return "YEAR"
    return st.get("type","ANY")

def kinds(actual, expected):
    if expected=="ANY": return 1.
    if expected=="DUR": return 1. if actual=="DUR" else .10
    if expected=="YEAR": return 1. if actual=="YEAR" else .10
    if expected=="NUM": return 1. if actual=="NUM" else .25 if actual in {"DUR","YEAR","DATE"} else .05
    if expected=="DATE": return 1. if actual in {"DATE","YEAR"} else .1
    return 1. if actual in core.TYPE_OK.get(expected,{expected}) else .22 if actual=="PHRASE" else .12

def _candidate_span(sent, start, end, kind, source):
    text=sent.doc.text[start:end]
    if not text.strip() or len(text.split())>24:
        return None
    strip_chars=" \t\r\n,;:" + chr(34) + chr(39)
    leading=len(text)-len(text.lstrip(strip_chars)); trailing=len(text)-len(text.rstrip(strip_chars+".!?"))
    start+=leading
    end-=trailing
    if end<=start: return None
    span=sent.doc.char_span(start,end,alignment_mode="expand")
    if span is None: return None
    return Span(sent.doc.text[start:end],start,end,kind,source,span.root.i)

def candidates(sent):
    """Literal candidates beyond darts: NER, noun/relative phrases, and measures."""
    out={}
    priority={"regex":3,"ner":2,"noun":1,"clause":0}
    def add(a,b,typ,source):
        span=_candidate_span(sent,a,b,typ,source)
        if not span: return
        key=(span.start,span.end,span.kind)
        if key not in out or priority[source]>priority[out[key].source]:
            out[key]=span
    for e in sent.ents:
        add(e.start_char,e.end_char,NER_MAP.get(e.label_,"MISC"),"ner")
    for m in DURATION.finditer(sent.text):
        add(sent.start_char+m.start(),sent.start_char+m.end(),"DUR","regex")
    for m in MONTH_YEAR.finditer(sent.text):
        add(sent.start_char+m.start(),sent.start_char+m.end(),"DATE","regex")
    for m in YEAR.finditer(sent.text):
        add(sent.start_char+m.start(),sent.start_char+m.end(),"YEAR","regex")
    for m in COUNTS.finditer(sent.text):
        add(sent.start_char+m.start(1),sent.start_char+m.end(1),"NUM","regex")
    for chunk in sent.noun_chunks:
        if chunk.root.pos_ not in {"NOUN","PROPN","NUM"}:
            continue
        add(chunk.start_char,chunk.end_char,"PHRASE","noun")
        # Relative clauses and prepositional complements can carry a complete
        # descriptive answer not represented by a named entity or dart.
        subtree=list(chunk.root.subtree)
        if subtree and all(sent.start<=t.i<sent.end for t in subtree):
            if len(subtree)<=24 and len(subtree)>len(chunk):
                a,b=min(t.idx for t in subtree),max(t.idx+len(t) for t in subtree)
                add(a,b,"PHRASE","clause")
    return list(out.values())

def phrase_in(text, name):
    key=norm(name)
    if not key:
        return False
    return (" "+key+" ") in (" "+norm(text)+" ")

def relation_terms(nlp, text, anchors):
    excluded=set(t.lemma_.lower() for t in nlp(" ".join(anchors)) if not t.is_punct)
    return {t.lemma_.lower() for t in nlp(text) if (not t.is_stop and not t.is_punct
            and t.pos_ in {"NOUN","VERB","ADJ","ADV"} and t.lemma_.lower() not in excluded)}

def distance(positions, token, default=25):
    return min(25, min((abs(token-i) for i in positions), default=default))

def _numeric_context(text, span, expected, field_start):
    if expected=="NUM":
        i=span.end-field_start
        following=text[max(0,i):max(0,i)+22].lower()
        if re.match(r"\s*(?:times?|years?|people|persons|episodes|deaths|cases|members|seats|children|km|kilometers|%|percent)\b",following):
            return .8
        if span.kind=="NUM" and YEAR.fullmatch(span.text):
            return -.9
    if expected=="DUR" and span.kind=="DUR":
        return .9
    if expected=="DATE" and span.kind=="DATE" and MONTH_YEAR.fullmatch(span.text):
        return .45
    return 0.

class Extractor:
    """Sentence-level embedding and lexical/structural evidence reranking.

    All candidates are literal offsets; scores are heuristic compatibility,
    not a claim that a sentence logically entails a proposition.
    """
    def __init__(self,mem,models,nlp):
        self.m,self.models,self.nlp=mem,models,nlp
        self.docs={}
        self.sentcache={}

    def sentences(self,pid):
        if pid in self.sentcache: return self.sentcache[pid]
        p=self.m.P[pid]
        docs=[("text",self.nlp(p["text"])),("title",self.nlp(p["title"]))]
        self.docs[pid]=docs
        records=[]
        for field, doc in docs:
            for sent in doc.sents:
                if sent.text.strip():
                    records.append((field,sent))
        self.sentcache[pid]=records
        return records

    def local(self,pid,subq,anchors,target=None,expected="ANY"):
        records=self.sentences(pid)
        if not records: return []
        qv=self.models.embed(subq)
        vecs=self.models.vectors([s.text for _,s in records],document=True)
        sims=vecs@qv
        cues=relation_terms(self.nlp,subq,anchors)
        p=self.m.P[pid]
        result=[]
        for i,((field,sent),sim) in enumerate(zip(records,sims)):
            containing=[a for a in anchors if phrase_in(sent.text,a)]
            near=[a for a in anchors if phrase_in(p["title"],a) or
                  (i>0 and records[i-1][0]==field and phrase_in(records[i-1][1].text,a))]
            anchor_cov=(len(containing)+.35*len(set(near)-set(containing)))/max(1,len(anchors))
            toks={t.lemma_.lower() for t in sent}
            cue_cov=len(toks&cues)/max(1,len(cues))
            cuepos=[t.i for t in sent if t.lemma_.lower() in cues]
            ancpos=[t.i for t in sent for a in containing if
                    norm(t.text) and norm(t.text) in norm(a).split()]
            base=3.0*float(sim)+1.1*anchor_cov+.55*cue_cov
            if target is not None:
                if phrase_in(sent.text,target):
                    result.append({"score":base+1.0,"field":field,"sentence":sent.text})
                else:
                    result.append({"score":base-1.0,"field":field,"sentence":sent.text})
                continue
            for span in candidates(sent):
                if any(norm(span.text)==norm(a) for a in anchors):
                    continue
                tw=kinds(span.kind,expected)
                score=base+1.1*math.log(max(tw,.01))
                score-=.045*distance(ancpos,span.token)+.075*distance(cuepos,span.token,default=12)
                score+=_numeric_context(sent.text,span,expected,sent.start_char)
                if field=="title":
                    score-=.35
                if expected=="ANY":
                    if span.kind=="PHRASE" and 2<=len(span.text.split())<=16:
                        score+=.18
                if span.kind=="NUM" and expected=="DATE":
                    score-=.5
                result.append({"score":score,"type_weight":tw,"pid":pid,"field":field,
                               "start":span.start,"end":span.end,"text":span.text,
                               "kind":span.kind,"source":span.source,"sentence":sent.text,
                               "sentence_similarity":float(sim),"anchor_coverage":anchor_cov,
                               "cue_coverage":cue_cov})
        return result

    def bridge_quality(self,chain,plan):
        names={}
        detail=[]
        for j,pid,src,binding in chain:
            if isinstance(binding,tuple):
                continue
            subq=core.fill(plan[j]["q"],names)
            source=[self.m.name(e) for e in src if e!="const"]
            if not source:
                source=[self.m.name(e) for e in self.m.constants_in(subq)]
            name=self.m.name(binding)
            options=self.local(pid,subq,source,target=name)
            score=max((r["score"] for r in options),default=-1.)
            detail.append({"step":j,"pid":pid,"q":subq,"name":name,"compatibility":score})
            names[j]=name
        return (float(np.mean([d["compatibility"] for d in detail])) if detail else 0.),names,detail

def _value(text, kind):
    if kind in {"DATE","YEAR"}:
        from dateparser import parse
        dt=parse(text,settings={"RELATIVE_BASE":__import__("datetime").datetime(2000,1,1)})
        return dt.toordinal() if dt else None
    match=re.search(r"\d[\d,]*(?:\.\d+)?",text)
    return float(match[0].replace(",","")) if match else None

def compare_sinks(question, winners, mem, plan):
    """Only explicit deterministic comparisons; otherwise abstain."""
    if len(winners)!=2:
        return "",None
    a,b=winners
    low=question.lower()
    same=re.search(r"^(?:do|does|did|is|are|was|were|have|has|had)\b.*\bsame\b",low)
    if same:
        return ("yes" if norm(a["text"])==norm(b["text"]) else "no"),None
    minq=re.search(r"\b(first|earlier|older|shorter|fewer|less|earliest|oldest)\b",low)
    maxq=re.search(r"\b(later|younger|longer|more|latest|youngest)\b",low)
    if not minq and not maxq:
        return "",None
    va,vb=_value(a["text"],a["kind"]),_value(b["text"],b["kind"])
    if va is None or vb is None or va==vb or a["kind"]!=b["kind"]:
        return "",None
    winner=a if ((va<vb) if minq else (va>vb)) else b
    # Pick a named initial constant from the winning branch; require literal
    # occurrence in the recovered evidence. No generated or inferred name.
    for j,pid,src,_ in winner["chain"]:
        if src != ("const",):
            continue
        for e in mem.constants_in(plan[j]["q"]):
            name=mem.name(e)
            if locate(mem.P[pid],name):
                return name,pid
    return "",None

def answer_planonly(question,plan,mem,scorer,extractor,cfg=CFG,hypotheses=8):
    search=core.FoldedSearch(scorer,frontier=cfg["frontier"])
    tables=search.run(plan)
    sinks=core.sinks(plan)
    winners=[]
    other_pids=[]
    trace=[]
    for j in sinks:
        front=search.frontier(tables[j],hypotheses)
        if not front:
            continue
        best_prior=max(score[0] for _,score in front)
        options=[]
        for key,(score,_) in front:
            chain=search.chain(tables,plan,j,key)
            if not chain:
                continue
            pid=chain[-1][1]
            other_pids.extend(x[1] for x in chain)
            bridge,names,detail=extractor.bridge_quality(chain,plan)
            subq=core.fill(plan[j]["q"],names)
            src=chain[-1][2]
            anchors=[mem.name(e) for e in src if e!="const"]
            if not anchors:
                anchors=[mem.name(e) for e in mem.constants_in(subq)]
            expected=answer_kind(plan[j],subq)
            prior=.35*max(-6.,math.log(max(score,1e-30)/max(best_prior,1e-30)))
            candidates_=extractor.local(pid,subq,anchors,expected=expected)
            for c in candidates_:
                c.update(total_score=c["score"]+prior+.35*bridge,
                         orbit_score=score,bridge_quality=bridge,expected=expected,
                         subq=subq,chain=chain,bridge_details=detail,step=j)
            options.extend(candidates_)
        if not options:
            continue
        # Hard shape constraint only when compatible quantities/dates exist.
        if options[0]["expected"] in {"NUM","DATE","DUR","YEAR"}:
            strict=[c for c in options if c["type_weight"]==1.]
            if strict:
                options=strict
        options.sort(key=lambda c:(-c["total_score"],c["pid"],c["start"],c["end"]))
        winner=options[0]
        winners.append(winner)
        trace.append({"step":j,"winner":winner,"alternatives":[
            {k:c[k] for k in ("text","pid","kind","total_score","expected")} for c in options[:5]]})
    pred=""
    pids=[x[1] for w in winners for x in w["chain"]]
    compare_pid=None
    if len(winners)==len(sinks)==1:
        pred=winners[0]["text"]
    elif len(winners)==len(sinks)==2:
        pred,compare_pid=compare_sinks(question,winners,mem,plan)
    ids=context(mem,scorer,question,pids+other_pids,k=cfg["ctx_k"])
    if compare_pid is not None and compare_pid not in ids:
        ids=(ids[:cfg["ctx_k"]-1]+[compare_pid])
    if pred and pred not in {"yes","no"} and not any(locate(mem.P[pid],pred) for pid in ids):
        candidate=next((w["pid"] for w in winners if locate(mem.P[w["pid"]],pred)),None)
        if candidate is None:
            pred=""
        else:
            ids=(ids[:cfg["ctx_k"]-1]+[candidate])
    return pred,ids,{"trace":trace,"witnesses":[w["chain"] for w in winners],"sink_count":len(sinks),
                    "answered_sinks":len(winners),"relevance_not_entailment":True}

"""Question-only compilation assistance. This module has no memory or reader API.

The LLM may propose syntax, never a binding. All references are typed structural
placeholders; only the retrieval engine can ground them in literal evidence.
"""
import json
import re
from .nomen import Program, Slot, Ref, compile_question, parser, norm

REF = re.compile(r'\[R([0-5])\]')
ASSISTED = ('nomen_full_llm_correct', 'nomen_full_llm_compile')
SYSTEM = """Compile an English multi-hop question into unresolved nominal references, not answers. You receive only the question and optionally a fallible syntactic draft. Do not use world knowledge. Never identify any unknown entity, invent facts, add proper names, numbers, relations or constraints. Preserve all explicit entities, negation, comparison and requested answer semantics.
Return ONE JSON object, no commentary: {"slots":[{"id":0,"description":"the director of Film Azur","head":"director"}],"terminals":["Where was [R0] born?"]}.
Each slot describes exactly one hidden entity, with a singular nominal head copied from the question. Use [R0], [R1], etc. ONLY to refer to earlier slots; innermost first, sequential IDs, at most six slots. Use 1 or 2 terminal query strings; every slot must ultimately feed a terminal. Do not create slots for final dates, numbers, yes/no or answer values. For a comparison use parallel referents and a terminal per side where appropriate. A question needing no intermediate entity uses slots=[] and the unchanged original question as its sole terminal.
Keep the wording close to the question, except necessary grammatical changes. If a draft is supplied, preserve correct pieces and fix only mistakes in syntax, dependency scope, parallel branches or missing references. Do not add any facts.
Example: In which country is the university where the director of Film Azur studied?
Output: {"slots":[{"id":0,"description":"the director of Film Azur","head":"director"},{"id":1,"description":"the university where [R0] studied","head":"university"}],"terminals":["In which country is [R1]?"]}
Example: Which film has the director who was born first, Film Azur or Film Ruby?
Output: {"slots":[{"id":0,"description":"the director of Film Azur","head":"director"},{"id":1,"description":"the director of Film Ruby","head":"director"}],"terminals":["When was [R0] born?","When was [R1] born?"]}"""

# Function words and harmless grammar normalization only; no new content words.
GRAMMAR=set('a an the of in on at by from for to with as is are was were be been being do does did has have had who whom whose what which when where how why that this these those and or not than both each either its their his her it they he she s'.split())


def template_text(t):
    return ''.join(f'[R{x.id}]' if isinstance(x,Ref) else x for x in t)


def spec(pg):
    return {'slots':[{'id':s.id,'description':template_text(s.template),'head':s.head} for s in pg.slots],
            'terminals':[template_text(t) for t in pg.terminal]}


def messages(question, mode, draft=None):
    if mode not in ASSISTED:raise ValueError('Unknown compiler mode')
    inp={'question':question}
    if mode=='nomen_full_llm_correct':
        if draft is None:raise ValueError('Correction requires a draft')
        inp['syntactic_draft']=spec(draft)
    return [{'role':'system','content':SYSTEM},{'role':'user','content':json.dumps(inp,ensure_ascii=False)}]


def _unique(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError('duplicate JSON key')
        out[k]=v
    return out


def parse(raw, question, anchors=()):
    """Strict, bounded grammar; raises rather than guessing malformed output.

    Lexical constraints block new content tokens, not semantic equivalence.
    A syntactically valid candidate may still misinterpret a question.
    """
    if not isinstance(raw,str) or len(raw)>12000:raise ValueError('oversized compiler output')
    raw=raw.strip()
    fence=re.fullmatch(r'```(?:json)?\s*([\s\S]+?)\s*```',raw,re.I)
    if fence:raw=fence[1]
    obj=json.loads(raw,object_pairs_hook=_unique)
    if not isinstance(obj,dict) or set(obj)!={'slots','terminals'}:raise ValueError('expected slots and terminals only')
    slots,terms=obj['slots'],obj['terminals']
    if not isinstance(slots,list) or len(slots)>6 or not isinstance(terms,list) or not 1<=len(terms)<=2:raise ValueError('invalid program size')
    doc=parser.nlp(question)
    words={t.lower_ for t in doc if not t.is_punct}|{t.lemma_.lower() for t in doc if not t.is_punct}|GRAMMAR
    original_words=set(re.findall(r'\b\w+\b',question.casefold()))
    def validate_text(s,limit):
        if not isinstance(s,str) or not s.strip() or len(s)>limit or '\n' in s or '\r' in s:raise ValueError('invalid template text')
        clean=REF.sub(' ',s)
        if '[' in clean or ']' in clean or '{' in clean or '}' in clean:raise ValueError('invalid placeholder')
        for t in parser.nlp(clean):
            if t.is_space or t.is_punct:continue
            if t.lower_ not in words and t.lemma_.lower() not in words and t.lower_ not in original_words:
                raise ValueError('new content token: '+t.text)
        # Preserve numerical literals strictly; no new years from the model.
        if set(re.findall(r'\d+',clean))-set(re.findall(r'\d+',question)):raise ValueError('new number')
        return s.strip()
    def template(s,max_ref):
        out=[];pos=0
        for m in REF.finditer(s):
            if m.start()>pos:out.append(s[pos:m.start()])
            i=int(m[1]);pos=m.end()
            if i>=max_ref:raise ValueError('forward/self/missing reference')
            out.append(Ref(i))
        if pos<len(s):out.append(s[pos:])
        return tuple(out)
    parsed=[];all_text=[]
    for i,sl in enumerate(slots):
        if not isinstance(sl,dict) or set(sl)!={'id','description','head'} or type(sl['id']) is not int or sl['id']!=i:raise ValueError('invalid slot schema or ID')
        desc=validate_text(sl['description'],400);head=validate_text(sl['head'],40).lower()
        if not re.fullmatch(r'[a-z][a-z-]*',head) or head in GRAMMAR or head not in words:raise ValueError('invalid head')
        if head not in {x.lemma_.lower() for x in parser.nlp(REF.sub(' ',desc))}|set(norm(desc).split()):raise ValueError('head not in description')
        t=template(desc,i);deps=tuple(dict.fromkeys(x.id for x in t if isinstance(x,Ref)))
        if not re.search(r'\w',REF.sub('',desc)):raise ValueError('empty description')
        parsed.append(Slot(i,desc,t,head,deps));all_text.append(desc)
    terminal=[]
    for t in terms:
        t=validate_text(t,600);terminal.append(template(t,len(parsed)));all_text.append(t)
    reachable={x.id for t in terminal for x in t if isinstance(x,Ref)}
    for s in reversed(parsed):
        if s.id in reachable:reachable.update(s.deps)
    if len(reachable)!=len(parsed):raise ValueError('unused slot')
    if not parsed and (len(terms)!=1 or norm(terms[0])!=norm(question)):raise ValueError('zero-slot terminal must be original')
    combined=norm(' '.join(all_text))
    if set(re.findall(r'\d+',question))-set(re.findall(r'\d+',' '.join(REF.sub('',t) for t in all_text))):raise ValueError('explicit number lost')
    if set(re.findall(r'\b(?:not|never|no|without)\b',question.casefold()))-set(re.findall(r'\b(?:not|never|no|without)\b',combined)):
        raise ValueError('negation lost')
    for anchor in anchors:
        if norm(anchor) and not re.search(r'(?<!\w)'+re.escape(norm(anchor))+r'(?!\w)',combined):raise ValueError('explicit anchor lost: '+anchor)
    # A comparison may express its operator via the original reader question;
    # its two branch queries must be different and source-grounded.
    if len(terminal)==2 and terminal[0]==terminal[1]:raise ValueError('duplicate terminal')
    return Program(tuple(parsed),tuple(terminal),True,'validated_question_only_assistance')


def accept(raw, question, draft, anchors, finish_reason=None):
    try:
        if finish_reason=='length':raise ValueError('compiler output truncated')
        candidate=parse(raw,question,anchors)
        return candidate,{'accepted':True,'changed':spec(candidate)!=spec(draft),'reason':None,'program':spec(candidate)}
    except (ValueError,TypeError) as exc:
        return draft,{'accepted':False,'changed':False,'reason':str(exc),'program':spec(draft)}

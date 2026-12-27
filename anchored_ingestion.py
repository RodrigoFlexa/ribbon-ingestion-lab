"""Anchored Ribbon: proposal coverage, local annotation, evidence-gated disk membership.

Raw episodes stay immutable. Literal spans and lexical access are NOT identity
assertions. A provisional disk is searchable but cannot imply equality with its
candidate disks. No benchmark questions, answers or labels enter this module.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import json
import re

from ingestion import (RuleExtractor, TYPES, NON_ENTITY, PRONOUNS, GENERIC,
                       mention, norm, base, block_keys, name_score, chunks,
                       title_usable, role)

NAMED = sorted(TYPES - NON_ENTITY)

def obj(fields):
    return {'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}

def arr(item): return {'type':'array','items':item}
STR={'type':'string'}
ANNOTATION_SCHEMA=obj({'groups':arr(obj({'type':{'type':'string','enum':NAMED},'ids':arr(STR)})),
    'refs':arr(obj({'id':STR,'to':STR})), 'reject':arr(STR),
    'add':arr(obj({'s':STR,'type':{'type':'string','enum':sorted(TYPES)},'to':STR}))})

ANNOTATION_PROMPT='''Annotate referents in one episode, using exact candidate IDs (not row numbers or generated names). Treat text and hints as observations. Group all named spans that refer to the SAME specific entity within this episode; distinct nested places, works and homonyms remain distinct. Keep both broad and nested names when each denotes a specific referent. Include title and body occurrences when supported. Types: PER=person, ORG=institution/company/group, LOC=place, WORK=book/film/song, EVENT=event, LAW=law, LANGUAGE=language, OTHER=other named entity or uncertain type. Choose the type from the evidence; a person's job is not an organization. For he/she/it/etc., refs maps an exact reference candidate ID to an explicit named candidate ID, only when supported. Dates, values, attributes, generic descriptors and unresolved references remain local. Reject only clearly nonreferential named candidates; omissions remain uncertain. Add a missing exact, contiguous, unique literal span with s,type,to (to is a named candidate ID for a same-referent alias/reference, or empty for independent entity). No paraphrases, inferred facts, or unobserved names. Output JSON only. Example: title 'Nora Finch'; text 'Nora Finch joined Bay Institute in Elm County. She joined in 2001.' candidates 0=Nora Finch (title), 1=Nora Finch, 2=Bay Institute, 3=Elm County, 4=She, 5=2001. Output {"groups":[{"type":"PER","ids":["0","1"]},{"type":"ORG","ids":["2"]},{"type":"LOC","ids":["3"]}],"refs":[{"id":"4","to":"1"}],"reject":[],"add":[]}.'''

DECISION_SCHEMA=obj({'decisions':arr(obj({'pair':STR,'verdict':{'type':'string','enum':['same','different','unknown']},'left_quote':STR,'right_quote':STR}))})
DECISION_PROMPT='''For each pair, determine whether the two observed references denote the SAME particular entity. Distinctive identical full names in compatible contexts are positive identity evidence even when the observations describe different facts. Different facts/activities alone do NOT imply different identity. Choose different only for concrete incompatible referents (distinct explicitly qualified places, film vs song, incompatible biographies, one is a containing place and the other a contained place). Choose unknown when a surname, common name or ambiguous evidence cannot distinguish them. Copy exact short supporting phrases from left and right context; for unknown use empty quotes. Quotes must be literal, not explanations. Examples:
left: 'Mira Lorne works at Dock Lab.' right: 'Mira Lorne published a paper.' -> same, quotes 'Mira Lorne' and 'Mira Lorne'.
left: 'River Dawn (film) premiered in 2001.' right: 'River Dawn (song) was recorded by a band.' -> different, quotes 'River Dawn (film)' and 'River Dawn (song)'.
left: 'Lee attended the meeting.' right: 'Alex Lee lives in Oslo.' -> unknown.
Return one decision per supplied pair, e.g. {"decisions":[{"pair":"0","verdict":"same","left_quote":"Mira Lorne","right_quote":"Mira Lorne"}]}.'''


class ProposalExtractor:
    """Overlapping, exact-span lattice; names from corpus titles are only proposals."""
    def __init__(self,nlp,episodes):
        self.nlp=nlp; self.rule=RuleExtractor(nlp,episodes); self.gaz=self.rule.gaz

    def propose(self,p,referential=False):
        ms,_=self.rule.extract(p); d={(m['start'],m['end']):m for m in ms}; doc=self.nlp(p['text'])
        def insert(a,b,t,kind):
            if (a,b) not in d:
                m=mention(p['id'],p['title'],p['text'],a,b,t,kind)
                if norm(m['surface']):d[(a,b)]=m
        # No greedy exclusion: a smaller name inside a larger NER span may
        # denote a distinct entity. Only spans present in this text are inserted.
        for i,t in enumerate(doc):
            if t.lower_ in PRONOUNS:insert(t.idx,t.idx+len(t.text),'REF','pronoun_proposal')
            if not t.text[:1].isupper():continue
            for length in range(1,min(self.rule.max_tokens,len(doc)-i)+1):
                sp=doc[i:i+length]
                if sp[-1].is_punct and sp.text not in self.gaz.get(norm(sp.text),set()):continue
                if norm(sp.text) in self.gaz:insert(sp.start_char,sp.end_char,'OTHER','overlap_title')
        # Split broad named phrases at non-PROPN tokens (e.g. Township of County).
        # Complete runs only, never arbitrary token substrings of a person's name.
        for ent in doc.ents:
            if ent.label_ not in ('GPE','LOC','FAC','ORG','WORK_OF_ART','EVENT'):continue
            i=ent.start
            while i<ent.end:
                if doc[i].pos_!='PROPN':i+=1;continue
                j=i+1
                while j<ent.end and doc[j].pos_=='PROPN':j+=1
                sp=doc[i:j]
                if len(sp)>=2 and (i!=ent.start or j!=ent.end):insert(sp.start_char,sp.end_char,'OTHER','nested_proper')
                i=j
        if referential:
            # Definite descriptions are possible local references, never
            # automatically global identities: "the college", "the director".
            for sp in doc.noun_chunks:
                if 2<=len(sp)<=8 and sp[0].lower_ in ('the','this','that') and sp.root.pos_=='NOUN':
                    insert(sp.start_char,sp.end_char,'DESC','description_proposal')
        # Re-annotate by LLM, don't let the original heuristic pre-commit refs.
        for m in d.values():
            m['ref']=None; m['annotation']='unreviewed';m['group']=None;m['source_type']=m['type']
        return sorted(d.values(),key=lambda x:(x['start'],x['end']))


def annotate(p,proposals,api,chunk_limit=1250,batch_size=32,max_output=1200,referential=False):
    """Compile groups from explicit IDs; preserve omissions as unreviewed spans.

    Chunk/batch boundaries never force local identity. Unreviewed names are
    searchable provisional disks, not silently asserted to be confirmed.
    """
    out=[];stats=Counter()
    for ci,(offset,body) in enumerate(chunks(p['text'],chunk_limit)):
        # Keep boundary-crossing spans in inventory; if not fully inside any
        # segment they are emitted below as unreviewed, rather than dropped.
        ms=[m for m in proposals if (m['start']==-1 and ci==0) or offset<=m['start']<m['end']<=offset+len(body)]
        byid={str(i):m for i,m in enumerate(ms)}; added=[]; local_groups={}; blocked=set(); ref_requests=[]
        inventory=[{'id':i,'s':m['surface'],'hint':m['type'],'at':m['start']-offset if m['start']>=0 else -1} for i,m in byid.items()]
        # Fit context even for dense text by reducing each segment's batch size.
        keys=list(byid)
        for bi in range(0,max(1,len(keys)),batch_size):
            allowed=set(keys[bi:bi+batch_size]); inv=[x for x in inventory if x['id'] in allowed]
            payload=json.dumps({'title':p['title'],'text':body,'candidates':inv},ensure_ascii=False)
            with api.stage('annotate'):
                prompt=ANNOTATION_PROMPT
                if referential:
                    prompt+='\nNER hints are fallible: ATTR may actually name a specific organization, people-group, or language (e.g. Western Catalan). Do not turn a generic nationality/adjective into an entity. Definite descriptions such as "the college" may refer to an explicit named anchor: use refs for these DESC candidates, never a named group unless this exact span is a proper name. Never group a date, quantity, pronoun or unresolved description as an independent entity.'
                raw=api.chat([{'role':'system','content':prompt},{'role':'user','content':payload}],fmt=ANNOTATION_SCHEMA,num_predict=max_output)
            try:ans=json.loads(raw);assert isinstance(ans,dict)
            except (ValueError,AssertionError):stats['invalid_annotation']+=1;continue
            def items(key):
                v=ans.get(key,[])
                if not isinstance(v,list):stats['invalid_annotation']+=1;return []
                return v
            for gi,g in enumerate(items('groups')):
                if not isinstance(g,dict) or g.get('type') not in NAMED or not isinstance(g.get('ids'),list):stats['invalid_group']+=1;continue
                ids=[x for x in g['ids'] if isinstance(x,str) and x in allowed and
                     (byid[x]['role']=='entity' or (referential and byid[x]['type']=='ATTR' and g['type'] in ('ORG','LANGUAGE','OTHER','LOC')))]
                if len(ids)!=len(g['ids']):stats['invalid_group']+=1
                gid=f'{ci}:{bi}:{gi}'
                for k in dict.fromkeys(ids):
                    if k in local_groups:
                        blocked.add(k);stats['conflicting_groups']+=1;continue
                    local_groups[k]=(gid,g['type'])
            for k in items('reject'):
                if isinstance(k,str) and k in allowed and byid[k]['role']=='entity':
                    byid[k]['annotation']='rejected';stats['explicit_reject']+=1
            for ref in items('refs'):
                if isinstance(ref,dict) and isinstance(ref.get('id'),str) and isinstance(ref.get('to'),str) and ref['id'] in allowed and ref['to'] in allowed:
                    ref_requests.append((ref['id'],ref['to']))
                else:stats['invalid_ref']+=1
            for add in items('add'):
                if not isinstance(add,dict):stats['invalid_add']+=1;continue
                s,t,to=add.get('s'),add.get('type'),add.get('to')
                if not isinstance(s,str) or not s.strip() or not isinstance(t,str) or t not in TYPES or not isinstance(to,str) or (to and to not in allowed):stats['invalid_add']+=1;continue
                pattern=(r'(?<!\w)' if s[0].isalnum() else '')+re.escape(s)+(r'(?!\w)' if s[-1].isalnum() else '')
                hits=list(re.finditer(pattern,body,re.I))
                if len(hits)!=1:stats['invalid_add']+=1;continue
                a,b=hits[0].span();a+=offset;b+=offset
                if any(m['start']==a and m['end']==b for m in ms+added):continue
                # A full sentence is never a new named span; prevent the known
                # failure mode while allowing long titles and nested names.
                if t in NAMED and (not norm(s) or len(s.split())>15 or re.search(r'[.!?]\s+\w',s) or norm(s).split()[-1] in {'of','in','at','the','a','an','and','for','to','from'}):stats['invalid_add']+=1;continue
                m=mention(p['id'],p['title'],p['text'],a,b,t,'llm_add')
                m['annotation']='reviewed';m['group']=f'add:{ci}:{bi}:{len(added)}';added.append(m)
                for_ref=byid.get(to)
                if for_ref and for_ref['role']=='entity':m['local_to']=for_ref['mid']
                stats['accepted_add']+=1
        for k,m in byid.items():
            if k in local_groups and k not in blocked and m['annotation']!='rejected':
                m['group'],m['annotation_type']=local_groups[k];m['type']=m['annotation_type'];m['annotation']='reviewed';m['role']=role(m['type'],m['surface'])
            elif m['role']=='entity' and m['annotation']!='rejected':
                m['group']='singleton:'+m['mid'];m['annotation']='unreviewed';stats['unreviewed']+=1
            elif m['role']!='entity':m['annotation']='local'
        # Entity type is evidence, not identity. Retain the NER/LLM disagreement
        # and avoid asserting a single type for inconsistent local groups.
        grouped=defaultdict(list)
        for m in ms:
            if m['role']=='entity' and m['annotation']=='reviewed':grouped[m['group']].append(m)
        for g in grouped.values():
            types={m['annotation_type'] for m in g}
            types.update(m['source_type'] for m in g if m['kind']=='ner' and m.get('source_type') in NAMED and m['source_type']!='OTHER')
            concrete=types-{'OTHER'}
            for m in g:
                m['type_evidence']=sorted(types)
                if len(concrete)>1: m['type']='OTHER';stats['type_conflict']+=1
        # Apply aliases after entity group decisions; only accepted anchors count.
        for m in added:
            target=next((x for x in ms if x['mid']==m.get('local_to') and x['annotation']=='reviewed'),None)
            if target:
                if m['role']=='entity' and m['type'] in (target['type'],'OTHER'):m['group']=target['group']
                elif m['role']=='reference':m['ref']=target['mid']
        for k,to in ref_requests:
            if not isinstance(k,str) or not isinstance(to,str) or k not in byid or to not in byid:stats['invalid_ref']+=1;continue
            x,y=byid[k],byid[to]
            if (x['role']=='reference' or (referential and x['type']=='DESC')) and y['role']=='entity' and y['annotation']=='reviewed':
                if x['type']=='DESC':x['type']='REF';x['role']='reference';stats['description_resolved']+=1
                if x['ref'] and x['ref']!=y['mid']:x['ref']=None;stats['conflicting_ref']+=1
                else:x['ref']=y['mid'];x['annotation']='reviewed'
            else:stats['invalid_ref']+=1
        out.extend(ms+added)
    seen={m['mid'] for m in out}
    for m in proposals:
        if m['mid'] not in seen:
            m['group']='singleton:'+m['mid'] if m['role']=='entity' else None
            out.append(m);stats['boundary_unreviewed']+=1
    return sorted(out,key=lambda x:(x['start'],x['end'])),dict(stats)


def entity_groups(ms):
    d=defaultdict(list)
    for m in ms:
        if m['role']=='entity' and m.get('annotation')!='rejected':d[m.get('group') or m['mid']].append(m)
    # A nested compound and its named argument cannot become identical just
    # because the LLM grouped them: e.g. 'Township of Ash County' vs 'Ash County'.
    # Preserve the original annotation ID and partition conflicting subgroups.
    result=[]
    def conflict(x,y):
        a,b=sorted((base(x['surface']),base(y['surface'])),key=len)
        return a!=b and f' {a} ' in f' {b} ' and any(w in b.split() for w in ('of','in','at','near'))
    for g in d.values():
        partition=[]
        for m in g:
            choices=[h for h in partition if not any(conflict(m,x) for x in h)]
            if len(choices)==1:choices[0].append(m)
            else:partition.append([m])
        result.extend(partition)
    return result


class DiskRegistry:
    """Alias buckets are address indexes, not unions. Provisional disks persist."""
    def __init__(self):self.disks={};self.index=defaultdict(set)
    def add(self,g,eid):
        r=self.disks.setdefault(eid,{'names':set(),'types':set(),'examples':[]})
        for m in g:
            r['names'].add(m['surface']);r['types'].update(m.get('type_evidence',[m['type']]))
            for key in block_keys(m['surface']):self.index[key].add(eid)
            if len(r['examples'])<6 and m['context'] not in r['examples']:r['examples'].append(m['context'])
    def candidates(self,g,k=4):
        ids=set().union(*(self.index[key] for m in g for key in block_keys(m['surface'])))
        cs=[]
        for eid in sorted(ids):
            r=self.disks[eid]; score=max(name_score(m['surface'],n,m['type']) for m in g for n in r['names'])
            # Type disagreement and title qualifiers are evidence, not blockers.
            if score>=.50:cs.append({'id':eid,'name':score})
        return sorted(cs,key=lambda x:(-x['name'],x['id']))[:k]


def decide(api,registry,pending):
    decisions={};stats=Counter();pairs=[];review=defaultdict(list)
    def clean(s):return s.replace(' [MENTION] ','').replace(' [/MENTION] ','')
    for key,g,cs in pending:
        for c in cs:
            disk=registry.disks[c['id']];left='\n'.join(dict.fromkeys(clean(m['context'])[:430] for m in g[:2]));right='\n'.join(clean(s) for s in disk['examples'][:2])[:800]
            pairs.append((key,c['id'],{'pair':str(len(pairs)),'left_names':list(dict.fromkeys(m['surface'] for m in g))[:6],
                'left_context':left,'right_names':sorted(disk['names'])[:6],'right_context':right}))
    for offset in range(0,len(pairs),3):
        batch=pairs[offset:offset+3];payload=[x[2] for x in batch]
        with api.stage('resolve'):
            raw=api.chat([{'role':'system','content':DECISION_PROMPT},{'role':'user','content':json.dumps(payload,ensure_ascii=False)}],fmt=DECISION_SCHEMA,num_predict=400)
        try:rows=json.loads(raw).get('decisions',[])
        except (ValueError,AttributeError):rows=[]
        allowed={x[2]['pair']:x for x in batch};seen={}
        for d in rows if isinstance(rows,list) else []:
            if not isinstance(d,dict):stats['invalid_decision']+=1;continue
            n,v,l,r=d.get('pair'),d.get('verdict'),d.get('left_quote'),d.get('right_quote')
            if not isinstance(n,str) or n not in allowed or n in seen or v not in ('same','different','unknown'):stats['invalid_decision']+=1;continue
            key,eid,src=allowed[n]
            valid=isinstance(l,str) and isinstance(r,str) and len(norm(l))>0 and len(norm(r))>0 and l.casefold() in src['left_context'].casefold() and r.casefold() in src['right_context'].casefold()
            # Distinctness must cite distinguishable observations, not identical
            # names. Lexical presence is checked here, not semantic entailment.
            if v!='unknown' and (not valid or (v=='different' and norm(l)==norm(r))):v='unknown';stats['unsupported_verdict']+=1
            seen[n]={'id':eid,'verdict':v,'left_quote':l if isinstance(l,str) else '', 'right_quote':r if isinstance(r,str) else ''}
        for n,(key,eid,src) in allowed.items():
            if n not in seen:stats['invalid_decision']+=1
            review[key].append(seen.get(n,{'id':eid,'verdict':'unknown','left_quote':'','right_quote':''}))
    for key,g,cs in pending:
        rs=review[key];same=[x['id'] for x in rs if x['verdict']=='same']
        if len(same)==1:decisions[key]=(same[0],'grounded_pair_same')
        elif rs and all(x['verdict']=='different' for x in rs):decisions[key]=('NEW','all_pairs_distinct')
        else:decisions[key]=('UNCERTAIN','ambiguous_pairs')
    return decisions,stats,dict(review)


def consolidate(ms,registry,api):
    gs=entity_groups(ms);candidates={};pending=[];choices={};stats=Counter();reviews={}
    for i,g in enumerate(gs):
        k=str(i);cs=registry.candidates(g);candidates[k]=cs
        if not any(m['annotation']=='reviewed' for m in g):choices[k]=('UNCERTAIN','unreviewed')
        elif cs:pending.append((k,g,cs))
        else:choices[k]=('NEW','no_candidate')
    if pending:
        d,s,reviews=decide(api,registry,pending);choices.update(d);stats.update(s)
    # Explicitly different local groups cannot silently collapse to one old disk.
    multi=Counter(v[0] for v in choices.values() if v[0] not in ('NEW','UNCERTAIN'))
    for i,g in enumerate(gs):
        k=str(i);choice,basis=choices[k];cs=candidates[k]
        if multi[choice]>1:choice,basis='UNCERTAIN','local_collision';stats['local_collision']+=1
        eid=choice if choice not in ('NEW','UNCERTAIN') else 'a:'+g[0]['mid']
        for m in g:
            m['clusters']=[eid];m['decision']=choice;m['basis']=basis;m['candidates']=cs
            m['candidate_reviews']=reviews.get(k,[])
            distinct={v['id'] for v in reviews.get(k,[]) if v['verdict']=='different'}
            m['soft_candidates']=[c['id'] for c in cs if c['id'] not in distinct] if choice=='UNCERTAIN' else []
        stats[choice if choice in ('NEW','UNCERTAIN') else 'LINK']+=1
        # Provisional evidence remains discoverable in future episodes, without
        # creating a transitive identity edge. Explicitly rejected spans do not.
        registry.add(g,eid)
    lookup={m['mid']:m for m in ms}
    for m in ms:
        if m['role']=='reference' and m['ref'] in lookup:m['clusters']=list(lookup[m['ref']]['clusters'])
    return dict(stats)


def replay(rows,reg):
    for row in rows:
        for g in entity_groups(row['mentions']):
            if g[0]['clusters']:reg.add(g,g[0]['clusters'][0])


def frames(p,ms,nlp):
    """Source sentence spans and ordered dards (tau), not inferred relations."""
    result=[]
    for s in nlp(p['text']).sents:
        members=[m['mid'] for m in ms if m['start']>=s.start_char and m['end']<=s.end_char]
        result.append({'start':s.start_char,'end':s.end_char,'dards':members})
    return result

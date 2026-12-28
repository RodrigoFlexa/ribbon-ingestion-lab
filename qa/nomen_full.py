"""Higher-recall NOMEN/Ribbon development variant; never calls a generative model.

Restores the pilot's additive retrieval, continuation checks, seed expansion,
closure and competing derivations. Optionally adds a frozen extractive pointer
to the literal mention + CE binder. No generative client is imported here.
"""
from collections import defaultdict
import itertools
import re

from .nomen import (Search, State, Slot, Binding, Ref, Occurrence, compile_question, render,
                    norm, order, ls, STOP, GENERIC_ENTITY)


TYPES = defaultdict(set)
for lab, heads in {
    'PERSON': 'person man woman author writer director actor actress singer composer player founder spouse wife husband father mother son daughter president performer producer child brother sister uncle grandfather grandmother king queen leader artist musician owner inventor explorer character star politician coach manager host creator operator designer architect successor predecessor member screenwriter editor painter lyricist narrator winner',
    'ORG': 'company band team club university organization label party publisher network school league group institution agency manufacturer broadcaster employer subsidiary studio college army developer distributor record operator member performer owner creator founder producer winner designer',
    'GPE': 'city country state town capital county nation province place birthplace district region municipality area village location territory continent hometown headquarters republic island language religion',
    'LOC': 'river mountain region continent island sea lake body place area ocean location',
    'FAC': 'stadium airport building bridge place location station school university',
    'NORP': 'country language religion party group nationality tribe people ethnicity',
    'WORK_OF_ART': 'film movie novel book album song series show play game magazine newspaper opera musical work',
    'EVENT': 'war battle event tournament championship game festival election',
}.items():
    for head in heads.split(): TYPES[head].add(lab)
ALIASES = {'PER': 'PERSON', 'LOC': 'LOC', 'WORK': 'WORK_OF_ART'}
FULL_METHODS = ('rag_hybrid_full', 'ribbon_full_static', 'nomen_full', 'nomen_full_no_lookahead', 'nomen_full_no_bridge',
                'nomen_full_no_reduce', 'nomen_full_no_ribbon', 'nomen_full_no_pointer')


class FullSearch(Search):
    def __init__(self, mem, embedder, ranker, **kwargs):
        super().__init__(mem, embedder, ranker, **kwargs)
        self.titles = defaultdict(set)
        for p in mem.P:
            title = p['title']
            for key in {norm(title), norm(re.sub(r'\s*\([^)]*\)', '', title))}:
                if key: self.titles[key].add(p['id'])
        self.considered = set()
        self.use_ribbon = True
        self.use_pointer = self.pointer is not None

    def start(self):
        super().start()
        self.considered.clear()

    def cards(self, names):
        if not self.use_ribbon:return set()
        ids = set(self.mem.disk_pool(names))
        for name in names: ids.update(self.titles.get(norm(name), ()))
        return ids

    def rank_full(self, q, names=(), small=False):
        ns = tuple(sorted(set(names)))
        key = ('full', q, ns, small, self.use_ribbon)
        self.stats['rank_requests'] += 1
        if key in self.cache: return self.cache[key]
        self.stats['dense_queries'] += 1
        ds = self.mem.emb @ self.embedder.embed(q)
        # Preserve the global pool; add lexical and per-referent retrieval
        # instead of using cards to displace global candidates.
        global_n, lex_n, card_n = (4, 2, 2) if small else (24, 8, 6)
        base = order(ds, global_n)
        lex = order(self.lexical.scores(q), lex_n)
        per = [order(ds, card_n, self.cards([n])) for n in ns[:6]]
        ids = list(dict.fromkeys(base + lex + [p for group in per for p in group]))
        self.considered.update(ids)
        self.stats['ce_pairs'] += len(ids)
        raw = self.ranker.score([(q, self.mem.text[p]) for p in ids])
        cards = set.union(set(), *(self.cards([n]) for n in ns))
        # Weak domain preference, not an exclusion of non-card passages.
        out = sorted([(p, ls(v) + (.15 if p in cards else 0.)) for p,v in zip(ids,raw)],
                     key=lambda x: (-x[1], x[0]))
        self.cache[key] = out
        return out

    def names(self, q, st):
        return list(dict.fromkeys(self.mem.anchors(q) + [v for v in st.map.values() if v.casefold() in q.casefold()]))

    def typed_bind(self, slot, q, ranks, names):
        # Preserve literal offsets. Soft type compatibility is used in the
        # actual state score, not merely in the preliminary shortlist.
        pairs, cand = [], []
        want = TYPES.get(slot.head, set())
        passages=ranks[:self.point_passages]
        ptr={}
        if self.use_pointer and passages:
            query=('Who is ' if want=={'PERSON'} else 'What is ')+q.rstrip('?')+'?'
            spans=self.pointer.spans(query,[self.mem.text[p] for p,_ in passages])
            if len(spans)!=len(passages):raise ValueError('Pointer passage count mismatch')
            self.stats['pointer_passages']+=len(passages)
            ptr={p:ss for (p,_),ss in zip(passages,spans)}
        used={norm(n) for n in names}
        for pid, rho in passages:
            text=self.mem.text[pid]; occurrences=self.mem.occurrences(pid)
            candidates={(o.start,o.end):(o,0.) for o in self.shortlist(pid,q,names,slot.head)}
            for a,b,logp in ptr.get(pid,()):
                if not 0<=a<b<=len(text):raise ValueError('Invalid pointer offsets')
                surface=text[a:b];key=norm(surface)
                if not key or key in used or key in STOP or key in GENERIC_ENTITY or key.isdigit() or len(surface.split())>12:continue
                # Snap only to an overlapping literal mention, never to a
                # guessed canonical name; unknown spans remain weakly typed.
                exact=next((o for o in occurrences if o.start==a and o.end==b),None)
                if exact is None:
                    exact=next((o for o in occurrences if norm(o.surface)==key and o.start<b and a<o.end),None)
                occ=exact or Occurrence(pid,a,b,surface,'SPAN',tuple(sorted(self.mem.gazetteer.get(key,()))))
                if exact is None and not occ.keys and not any(c.isupper() for c in surface):continue
                confidence=.45*max(0.,1.+float(logp)/6.)
                k=(occ.start,occ.end);old=candidates.get(k)
                if old is None or confidence>old[1]:candidates[k]=(occ,confidence)
            for occ, bonus in candidates.values():
                lab = ALIASES.get(occ.label, occ.label)
                ty = 0. if not want or lab in want else (-.1 if lab in ('TITLE','SPAN') else -.65)
                pairs.append((q, occ.surface + '. ' + self.window(occ, q, names)))
                cand.append((occ,rho,ty+bonus))
        self.stats['span_ce_pairs'] += len(pairs)
        scored = [(o,rho,ls(v)+ty) for (o,rho,ty),v in zip(cand,self.ranker.score(pairs))]
        out, seen = [], set()
        for o,rho,sp in sorted(scored,key=lambda z:(-(z[1]+.5*z[2]),z[0].pid,z[0].start)):
            if norm(o.surface) in seen: continue
            assert self.mem.text[o.pid][o.start:o.end] == o.surface
            seen.add(norm(o.surface));out.append(Binding(slot.id,o,q,rho,sp))
            if len(out)>=self.refs:break
        return out

    def continuation(self, pg, st, next_slots, rendering='reduce'):
        # Only ask a deterministic, already grounded residual query. Evidence
        # used to justify the binding cannot also be its look-ahead witness.
        ready=[s.template for s in next_slots if all(i in st.map for i in s.deps)]
        if not ready:
            ready=[t for t in pg.terminal if all(x.id in st.map for x in t if isinstance(x,Ref))]
        if not ready:return 0.
        q=render(ready[0],st.map,pg.slots,rendering)
        ranks=self.rank_full(q,self.names(q,st),small=True)
        scores=[v for pid,v in ranks if pid not in st.witnesses]
        self.stats['lookahead_requests']+=1
        return .6*(max(scores) if scores else -3.)

    def bridge(self, q, seeds, anchors, used=(), cap=8):
        # A deterministic entity expansion from actual seed passages. Prefer
        # entities having a different passage/title card. Never use gold IDs.
        choices=[];seen=set();used=set(used)
        fake=Slot(0,q,(q,),'',())
        for pid,rho in seeds[:3]:
            for o in self.shortlist(pid,q,anchors,fake.head):
                key=norm(o.surface)
                if key in seen or (self.use_ribbon and not self.cards([o.surface])-{pid}):continue
                seen.add(key);choices.append((pid,rho,o))
        alternatives=[]
        for pid,rho,o in choices[:cap]:
            u=o.surface+'. '+q
            ranking=self.rank_full(u,[o.surface,*anchors],small=True)
            for rid,score in ranking[:4]:
                if rid==pid or rid in used:continue
                alternatives.append((rho+score,pid,rid,o))
        self.stats['bridge_queries']+=min(cap,len(choices))
        return sorted(alternatives,key=lambda z:(-z[0],z[1],z[2]))

    def retrieve(self,q,method,k=5,program=None):
        if method not in FULL_METHODS:
            if program is not None:raise ValueError('Injected program only supported by FullSearch')
            return super().retrieve(q,method,k)
        self.start()
        self.use_ribbon=method not in ('rag_hybrid_full','nomen_full_no_ribbon')
        self.use_pointer=self.pointer is not None and method!='nomen_full_no_pointer'
        rendering='none' if method=='nomen_full_no_reduce' else 'reduce'
        if method in ('ribbon_full_static','rag_hybrid_full'):
            rank=self.rank_full(q,self.mem.anchors(q))
            return [p for p,_ in rank[:k]],{'status':'STATIC','candidate_pids':sorted(self.considered),'cost':dict(self.stats)}
        use_lookahead=method!='nomen_full_no_lookahead'
        use_bridge=method!='nomen_full_no_bridge'
        anchors=self.mem.anchors(q)
        pg=program if program is not None else compile_question(q,self.mem.gazetteer)
        original=self.rank_full(q,anchors)
        info={'status':'NO_SLOTS','slots':[{'id':s.id,'head':s.head,'deps':s.deps} for s in pg.slots],
              'compile_supported':pg.supported,'compile_reason':pg.reason,'binding_mode':'literal_mentions_ce_pointer' if self.use_pointer else 'literal_mentions_ce',
              'ribbon':self.use_ribbon,'lookahead':use_lookahead,'bridge':use_bridge,'rendering':rendering}
        as_text=lambda t:''.join(f'[R{x.id}]' if isinstance(x,Ref) else x for x in t)
        info['program']={'slots':[dict(id=s.id,head=s.head,description=as_text(s.template)) for s in pg.slots],
                         'terminals':[as_text(t) for t in pg.terminal]}
        if not pg.slots:
            bridges=self.bridge(q,original,anchors) if use_bridge else []
            if bridges:
                _,p,r,o=bridges[0];ids=self.pack([p,r],[original],k)
                info['seed_bridge']={'pid':p,'target_pid':r,'surface':o.surface,'start':o.start,'end':o.end}
            else:ids=[p for p,_ in original[:k]]
            info.update(candidate_pids=sorted(self.considered),cost=dict(self.stats));return ids,info
        frontier=[State()];saved=[];sizes=[]
        for j,s in enumerate(pg.slots):
            proposed=[]
            for st in frontier:
                if any(i not in st.map for i in s.deps):continue
                u=render(s.template,st.map,pg.slots,rendering);ns=self.names(u,st)
                ranks=self.rank_full(u,ns)
                for b in self.typed_bind(s,u,ranks,ns):
                    child=State(st.bindings+(b,),st.score+b.relevance+.5*b.span_score)
                    if len(child.witnesses)>k:continue
                    # Continuation is a priority only; do not double-count it
                    # once the next actual evidence becomes part of the state.
                    pr=child.score+(self.continuation(pg,child,pg.slots[j+1:],rendering) if use_lookahead else 0.)
                    proposed.append((pr,child))
            if not proposed:break
            sizes.append(len(proposed));proposed.sort(key=lambda z:-z[0])
            frontier=[st for _,st in proposed[:self.beam]];saved.extend(frontier)
        derivations=[]
        for st in frontier:
            if len(st.bindings)!=len(pg.slots):continue
            qs=[render(t,st.map,pg.slots,rendering) for t in pg.terminal]
            ranks=[self.rank_full(u,self.names(u,st)) for u in qs]
            for comb in itertools.product(*(r[:5] for r in ranks)):
                required=tuple(dict.fromkeys(st.witnesses+tuple(x[0] for x in comb)))
                if len(required)>k:continue
                # A modest preference for independently supporting evidence.
                sc=st.score+sum(x[1] for x in comb)+.25*(len(required)-len(st.witnesses))
                derivations.append((sc,required,st,qs,ranks,comb))
        derivations.sort(key=lambda z:-z[0])
        if derivations:
            score,required,winner,qs,ranks,comb=derivations[0];ids=list(required)
            info.update(status='RESOLVED',score=score,terminals=qs)
            if use_bridge and len(ids)<k:
                bridges=self.bridge(q,list(comb),anchors+(list(winner.map.values()) if rendering=='reduce' else []),used=ids,cap=4)
                if bridges:
                    _,p,r,o=bridges[0];ids.append(r)
                    info['closure_bridge']={'pid':p,'target_pid':r,'surface':o.surface,'start':o.start,'end':o.end}
            # Retain evidence of competing derivations rather than round-robin
            # exclusively across the single winning terminal.
            extras={p:v for p,v in original}
            for rank in ranks:
                for p,v in rank[:5]:extras[p]=max(extras.get(p,-30.),v)
            distinct=set()
            for _,req,alt,_,rr,_ in derivations:
                sig=tuple(norm(v) for v in alt.map.values())
                if sig in distinct:continue
                distinct.add(sig)
                if len(distinct)>self.beam:break
                penalty=.2*(len(distinct)-1)
                for b in alt.bindings:extras[b.occurrence.pid]=max(extras.get(b.occurrence.pid,-30.),b.relevance-penalty)
                for rank in rr:
                    for p,v in rank[:4]:extras[p]=max(extras.get(p,-30.),v-penalty)
            ids=self.pack(ids,[sorted(extras.items(),key=lambda z:(-z[1],z[0]))],k)
        else:
            winner=max(saved,key=lambda st:(len(st.bindings),st.score),default=State())
            info['status']='PARTIAL' if winner.bindings else 'FALLBACK'
            ids=self.pack(winner.witnesses,[original],k)
        info['witnesses']=[dict(slot=b.slot,pid=b.occurrence.pid,start=b.occurrence.start,end=b.occurrence.end,
                                surface=b.occurrence.surface,query=b.query,rho=b.relevance,span_score=b.span_score,keys=b.occurrence.keys) for b in winner.bindings]
        info.update(frontier_sizes=sizes,candidate_pids=sorted(self.considered),cost=dict(self.stats))
        return ids,info

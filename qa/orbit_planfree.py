"""ORBIT: question (entities, types, clues), tau/sigma search, no generation.

Memory is immutable and corpus-only. No plans, gold labels, or chat clients
are accepted by this module. Scores are heuristic utilities, not probabilities.
"""
from collections import defaultdict
from dataclasses import dataclass
import math
import re

import numpy as np

from .textnorm import norm


WORD = re.compile(r"\w+(?:[-']\w+)*", re.UNICODE)
STOP = set(("a an the of in on at to for from by with and or is was were are be been being as that this "
            "which who whom whose what when where why how did does do has have had it its his her their "
            "they he she i you we our your my me him them there here also into about name named called "
            "some each per via up out off").split())
# Negation, ordinal, superlative and temporal words are deliberately retained.
TYPE_WORDS = {
    "country": ("LOC",), "countries": ("LOC",), "city": ("LOC",), "cities": ("LOC",),
    "location": ("LOC",), "place": ("LOC",), "continent": ("LOC",), "capital": ("LOC",),
    "state": ("LOC",), "town": ("LOC",), "river": ("LOC",), "island": ("LOC",),
    "person": ("PER",), "people": ("PER", "ORG"), "man": ("PER",), "woman": ("PER",),
    "organization": ("ORG", "MISC"), "company": ("ORG", "MISC"), "team": ("ORG", "MISC"),
    "university": ("ORG", "LOC"), "school": ("ORG", "LOC"), "band": ("ORG", "WORK"),
    "year": ("DATE", "NUM"), "date": ("DATE",), "day": ("DATE", "NUM"),
    "number": ("NUM",), "age": ("NUM", "DATE"), "population": ("NUM",),
    "film": ("WORK", "MISC"), "movie": ("WORK", "MISC"), "book": ("WORK", "MISC"),
    "novel": ("WORK", "MISC"), "play": ("WORK", "MISC"),
    "album": ("WORK", "MISC"), "song": ("WORK", "MISC"), "language": ("MISC",),
    "award": ("MISC", "WORK"), "event": ("MISC", "WORK"),
    "category": ("MISC",), "species": ("MISC",), "genus": ("MISC",),
    "nationality": ("LOC", "MISC"), "occupation": ("MISC",),
    # A role is useful as a clue even when it implies a likely type. Do not
    # remove these words from C when inferring a type from the question.
}
ROLE_TYPES = {"author": ("PER", "ORG"), "writer": ("PER", "ORG"),
              "director": ("PER", "ORG"), "producer": ("PER", "ORG"),
              "founder": ("PER", "ORG"), "composer": ("PER", "ORG"),
              "performer": ("PER", "ORG"), "creator": ("PER", "ORG"),
              "publisher": ("ORG", "PER")}
GENERIC_ENTITY = set(TYPE_WORDS)|set(ROLE_TYPES)|set("league division company group corporation organization team club person people work government country state region city town district american".split())


def words(text):
    return WORD.findall(text)


def stem(text):
    # Cheap corpus-compatible lexical normalization; never used for identity.
    t = norm(text)
    if len(t) > 5 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 5 and t.endswith("ing"):
        return t[:-3]
    if len(t) > 4 and t.endswith("ed"):
        return t[:-2]
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def ranked(scores, k, pool=None):
    ids = range(len(scores)) if pool is None else pool
    return sorted(ids, key=lambda i: (-float(scores[i]), i))[:k]


@dataclass(frozen=True)
class Query:
    entities: tuple
    entity_spans: tuple
    types: tuple
    type_spans: tuple
    clues: tuple
    clue_spans: tuple

    def audit(self):
        return dict(entities=list(self.entities), entity_spans=list(self.entity_spans),
                    types=dict(self.types), type_spans=list(self.type_spans),
                    clues=list(self.clues), clue_spans=list(self.clue_spans))


def analyze(question, mem):
    """Longest nonoverlapping identity spans; explicit type spans; residual cues.

    Weights are soft ranking hints, uncalibrated. Types are never hard filters.
    No guessed entity or generated text is introduced.
    """
    found = list(WORD.finditer(question))
    tokens = [m.group() for m in found]
    low = [t.lower() for t in tokens]
    occupied = set()
    entities, entity_spans = [], []
    for size in range(min(12, len(tokens)), 0, -1):
        for i in range(len(tokens)-size+1):
            indices = set(range(i, i+size))
            if occupied & indices:
                continue
            surface = question[found[i].start():found[i+size-1].end()]
            eid = norm(surface)
            if eid not in mem.E or not eid or eid.isdigit():
                continue
            # Normalization can remove a leading article, so "the company"
            # is still a generic single-token mention, not an entity anchor.
            if len(eid.split()) == 1 and (eid in STOP or eid in GENERIC_ENTITY
                              or len(eid) < 3 or not any(t[0].isupper() for t in tokens[i:i+size])):
                continue
            if size > 1 and all(t in STOP for t in low[i:i+size]):
                continue
            occupied |= indices
            entities.append(eid)
            entity_spans.append((found[i].start(), found[i+size-1].end(), eid))
    type_spans, labels = [], ()
    # The first explicit interrogative can also occur at the end of a question
    # ("... displayed in what state?"). Do not treat later relative clauses as
    # independent requests. No generated decomposition.
    for i, t in enumerate(low):
        if i in occupied or t not in ("who","whom","whose","where","when","how","what","which"):
            continue
        type_index=i
        if t in ("who", "whom", "whose"):
            labels = ("PER", "ORG")
        elif t == "where":
            labels = ("LOC",)
        elif t == "when":
            labels = ("DATE",)
        elif t == "how" and i+1 < len(low) and low[i+1] in ("many", "much", "old", "long"):
            labels = ("NUM", "DATE") if low[i+1] in ("old", "long") else ("NUM",)
            occupied.add(i+1)
            type_spans.append((found[i+1].start(), found[i+1].end(), low[i+1]))
        elif t in ("what","which"):
            # A small bounded nominal window allows modifiers ("what 1969
            # satire novel", "which taxonomic category"). Do not cross a named
            # entity or a second interrogative.
            for j in range(i+1,min(i+7,len(low))):
                if j in occupied or low[j] in ("who","whom","whose","when","where","what","which","how"):
                    break
                if low[j] in TYPE_WORDS:
                    labels=TYPE_WORDS[low[j]];type_index=j
                    break
                if low[j] in ROLE_TYPES:
                    labels=ROLE_TYPES[low[j]];type_index=None
                    break
        if labels:
            if type_index is not None:
                occupied.add(type_index)
                type_spans.append((found[type_index].start(),found[type_index].end(),low[type_index]))
        break
    # Broad ANY is represented by no type restriction. Alternatives are
    # weighted rather than an irrevocable top-1 classification.
    weights = tuple((t, 1.0 if i == 0 else .65/(1+.2*(i-1))) for i,t in enumerate(labels))
    clues, clue_spans = [], []
    for i,t in enumerate(low):
        if i in occupied or t in STOP or not stem(t):
            continue
        c = stem(t)
        clues.append(c)
        clue_spans.append((found[i].start(), found[i].end(), t))
    return Query(tuple(dict.fromkeys(entities)), tuple(sorted(entity_spans)), weights,
                 tuple(sorted(type_spans)), tuple(dict.fromkeys(clues)), tuple(clue_spans))


class Lexical:
    def __init__(self, mem):
        from rank_bm25 import BM25Okapi
        self.index = BM25Okapi([words((p["title"]+" "+p["text"]).lower()) for p in mem.P])

    def scores(self, question):
        return self.index.get_scores(words(question.lower()))


class Ranker:
    """Optional pretrained discriminative cross encoder, no chat interface."""
    def __init__(self, model, device="cpu"):
        import threading
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(str(model), device=device, max_length=384, local_files_only=True)
        self.lock = threading.Lock()

    def score(self, pairs):
        if not pairs:
            return []
        with self.lock:
            raw = np.asarray(self.model.predict(pairs, batch_size=24, show_progress_bar=False)).reshape(-1)
        if len(raw) != len(pairs) or not np.isfinite(raw).all():
            raise ValueError("Invalid cross-encoder scores")
        # Supports old versions returning logits and newer versions returning
        # logits or sigmoid outputs: use relative scores downstream.
        return raw.tolist()


@dataclass(frozen=True)
class Path:
    pids: tuple
    edges: tuple
    covered: frozenset
    anchors: frozenset
    value: float


class Search:
    def __init__(self, mem, encoder, ranker, beam=12, hops=3, pool=24, disk_cap=12, bridge_cap=8):
        self.mem, self.encoder, self.ranker = mem, encoder, ranker
        self.beam, self.hops, self.pool, self.disk_cap, self.bridge_cap = beam,hops,pool,disk_cap,bridge_cap
        self.lexical = Lexical(mem)
        self.tokens = [tuple(stem(t) for t in p["tok"]) for p in mem.P]
        self.terms = [frozenset(t for t in (*self.tokens[i], *(stem(x) for x in words(p["title"]))) if t)
                      for i,p in enumerate(mem.P)]
        self.types = []
        for p in mem.P:
            self.types.append(frozenset(d["type"] for d in p["darts"]))

    def _neural(self, question, ids):
        ids = sorted(set(ids))
        raw = self.ranker.score([(question,self.mem.P[p]["title"]+". "+self.mem.P[p]["text"]) for p in ids])
        if len(raw) != len(ids) or not np.isfinite(raw).all():
            raise ValueError("Invalid ranker results")
        # Absolute values are not calibrated; mix ranks on common candidates.
        order = sorted(zip(ids,raw),key=lambda x:(-x[1],x[0]))
        return {p:1/(1+i/8) for i,(p,_) in enumerate(order)}

    def retrieve(self, question, method, k=5):
        if method not in ("rag_dense", "hybrid_neural", "orbit_planfree"):
            raise ValueError(method)
        mem = self.mem
        dense = mem.emb @ self.encoder.embed(question)
        top = ranked(dense,self.pool)
        if method == "rag_dense":
            return top[:k], {"retrieval":method,"candidate_count":len(top)}
        lex = ranked(self.lexical.scores(question),self.pool)
        fusion = defaultdict(float)
        for ids in (top,lex):
            for i,p in enumerate(ids):
                fusion[p] += .5/(1+i/8)
        root = set(fusion)
        if method == "hybrid_neural":
            neural = self._neural(question,root)
            ids = sorted(root,key=lambda p:(-(.65*neural[p]+.35*fusion[p]),p))[:k]
            return ids, {"retrieval":method,"candidate_count":len(root),"neural_pairs":len(root)}
        q = analyze(question,mem)
        clues, anchors = frozenset(q.clues), frozenset(q.entities)
        # Cue-vector is made of original words only. No generated subqueries.
        clue_text = " ".join(question[a:b] for a,b,_ in q.clue_spans)
        cue_dense = mem.emb @ self.encoder.embed(clue_text) if clue_text else dense
        # Soft scores for complete question and remaining literal clues.
        semantic = .65*dense+.35*cue_dense
        local_cache = {}
        def local(p):
            if p not in local_cache:
                cv = clues & self.terms[p]
                av = frozenset(e for e in anchors if e in mem.pos[p])
                rel = float(np.clip((semantic[p]-.2)/.7,0,1))
                # Terminal type contributes a small bonus, not a gate for bridges.
                typ = max((w for t,w in q.types if t in self.types[p]),default=0.)
                local_cache[p] = (rel,cv,av,typ)
            return local_cache[p]
        def frac(x,y):
            return len(x)/max(1,len(y))
        def path_value(ps,cv,av,edge_values):
            rels = [local(p)[0] for p in ps]
            typ = local(ps[-1])[3]
            return (.30*max(rels)+.18*float(np.mean(rels))+.22*frac(cv,clues)
                    +.17*frac(av,anchors)+.08*typ
                    +.11*(float(np.mean(edge_values)) if edge_values else 0.)-.045*(len(ps)-1))
        for e in anchors:
            root.update(ranked(semantic,self.disk_cap,mem.disk.get(e,[])))
        seeds = [Path((p,),(),local(p)[1],local(p)[2],path_value((p,),local(p)[1],local(p)[2],[])) for p in sorted(root)]
        front = sorted(seeds,key=lambda s:(-s.value,s.pids))[:self.beam]
        # Retain a root for each anchor where possible (comparative questions).
        for e in sorted(anchors):
            options = [s for s in seeds if e in s.anchors]
            if options:
                best = min(options,key=lambda s:(-s.value,s.pids))
                if best not in front:
                    front.append(best)
        paths = list(seeds)
        expanded = 0
        for _ in range(1,self.hops):
            work = {}
            for state in front:
                p = state.pids[-1]
                here = mem.pos[p]
                cue_pos = [i for i,t in enumerate(self.tokens[p]) if t in clues]
                src_pos = [i for e in anchors for i in here.get(e,[])]
                if state.edges:
                    src_pos += here.get(state.edges[-1][0],[])
                prev_e = {edge[0] for edge in state.edges}
                bridges = []
                for e,positions in here.items():
                    disk = mem.disk.get(e,[])
                    if e in prev_e or len(disk)<2 or all(x in state.pids for x in disk):
                        continue
                    # Tau: distances in the passage's positioned ribbon.
                    near = min((abs(i-j) for i in positions for j in src_pos+cue_pos),default=25)
                    proximity = math.exp(-min(near,80)/30)
                    specificity = 1/(1+math.log1p(len(disk))/3)
                    bridges.append((.65*proximity+.35*specificity,e,positions,disk))
                for weight,e,pos,disk in sorted(bridges,key=lambda b:(-b[0],b[1]))[:self.bridge_cap]:
                    # Sigma: only actual occurrences in the same identity disk.
                    # Repeated passage and repeated identity cycles are forbidden.
                    candidates = (j for j in disk if j not in state.pids and e in mem.pos[j])
                    for dest in ranked(semantic,self.disk_cap,candidates):
                        _,cv,av,_ = local(dest)
                        ps = state.pids+(dest,)
                        covered,anch = state.covered|cv,state.anchors|av
                        edge = (e,p,dest,int(min(pos)),int(min(mem.pos[dest][e])),float(weight))
                        edges = state.edges+(edge,)
                        value = path_value(ps,covered,anch,[x[-1] for x in edges])
                        candidate = Path(ps,edges,covered,anch,value)
                        # Fold only equivalent terminal state and coverage; keep
                        # alternative roots and distinct visited passages.
                        key = (dest,covered,anch,frozenset(ps),e)
                        old = work.get(key)
                        if old is None or value > old.value:
                            work[key] = candidate
                        expanded += 1
            front = sorted(work.values(),key=lambda s:(-s.value,s.pids,s.edges))[:self.beam]
            paths.extend(front)
            if not front:
                break
        candidates = root | {p for s in paths for p in s.pids}
        neural = self._neural(question,candidates)
        def witness_score(s):
            return .75*s.value+.25*float(np.mean([neural[p] for p in s.pids]))
        witnesses = sorted((s for s in paths if s.edges),key=lambda s:(-witness_score(s),s.pids,s.edges))
        prior = defaultdict(float)
        for s in witnesses:
            for p in s.pids:
                prior[p] = max(prior[p],witness_score(s))
        chosen = []
        used = []
        covered, anch = set(),set()
        # A whole coherent path is evaluated against individual passages under
        # the same fixed budget. Never force a low-quality/oversized chain.
        while len(chosen)<k and len(chosen)<len(candidates):
            options = []
            for p in sorted(candidates-set(chosen)):
                rel,cv,av,typ = local(p)
                score = (.33*neural[p]+.18*rel+.12*fusion[p]+.17*prior[p]+.05*typ
                         +.09*frac(cv-covered,clues)+.10*frac(av-anch,anchors))
                options.append((score,(p,),None))
            for s in witnesses:
                missing = tuple(p for p in s.pids if p not in chosen)
                if not missing or len(missing)>k-len(chosen):
                    continue
                score = (.56*witness_score(s)+.17*float(np.mean([neural[p] for p in missing]))
                         +.09*frac(s.covered-covered,clues)+.10*frac(s.anchors-anch,anchors)
                         +.045-.025*(len(missing)-1))
                options.append((score,missing,s))
            _,ids,w = min(options,key=lambda x:(-x[0],x[1],x[2] is None))
            chosen.extend(ids)
            if w is not None:
                used.append(w)
            for p in ids:
                covered.update(local(p)[1]);anch.update(local(p)[2])
        def trace(s):
            return dict(pids=list(s.pids),score=witness_score(s),clues=sorted(s.covered),anchors=sorted(s.anchors),
                        edges=[dict(entity=e,source=p,dest=j,tau_pos=u,sigma_pos=v,utility=w) for e,p,j,u,v,w in s.edges])
        return chosen,dict(retrieval=method,query=q.audit(),candidate_count=len(candidates),
                           neural_pairs=len(candidates),expanded=expanded,
                           witnesses=[trace(s) for s in witnesses[:8]],selected_witnesses=[trace(s) for s in used])

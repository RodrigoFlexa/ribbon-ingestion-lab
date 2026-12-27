"""ORBIT next-generation retrieval: grounded, query-conditioned witness search.

All search functions accept only the question, predicted plan, and corpus.
The evidence representation deliberately does not store extracted relations.
Scores are ranking potentials, not probabilities or certificates.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import math
import re
from typing import Callable

import numpy as np

from .compat import core, locate, norm


@dataclass(frozen=True)
class Config:
    beam: int = 24
    histories: int = 3
    per_source: int = 28
    orbit_cap: int = 60
    dense_first: int = 20
    dense_hop: int = 8
    context_k: int = 7
    context_chars: int = 11500
    max_witnesses: int = 32
    beta: float = 20.0
    type_floor: float = .25
    tau_mode: str = "distance"  # distance, lexical, vector, contextual
    tau_shortlist: int = 14
    tau_weight: float = 2.8
    sigma_typed: bool = False
    sigma_adaptive: bool = False
    sigma_cross: float = .45
    sigma_context_weight: float = .30
    sigma_rescue: int = 28
    sigma_min_local: int = 4
    sigma_margin: float = .035
    meet_discovery: int = 40
    meet_edges: int = 14
    meet_weight: float = .85
    verify_budget: int = 3
    verify_margin: float = 2.5
    verify_bonus: float = 1.5
    verify_penalty: float = 2.2


@dataclass(frozen=True)
class Anchor:
    entity: str
    pid: int
    pos: int
    typ: str
    aliases: tuple[str, ...]

    @property
    def key(self):
        return self.entity, self.pid, self.pos


@dataclass(frozen=True)
class Edge:
    step: int
    pid: int
    inputs: tuple[Anchor, ...]
    output: Anchor | None
    query: str
    score: float
    components: tuple[tuple[str, float], ...]

    @property
    def key(self):
        return (self.step, self.pid, tuple(a.key for a in self.inputs),
                self.output.key if self.output else None)


@dataclass(frozen=True)
class Witness:
    edges: tuple[Edge, ...] = ()
    score: float = 0.

    def append(self, edge: Edge, adjustment=0.):
        if edge.step != len(self.edges):
            raise ValueError("Non-topological witness")
        return Witness(self.edges + (edge,), self.score + edge.score + adjustment)

    @property
    def pids(self):
        return tuple(dict.fromkeys(e.pid for e in self.edges))

    @property
    def key(self):
        return tuple(e.key for e in self.edges)


def validate_plan(plan):
    """Return syntactic violations; no gold or semantic oracle."""
    if not isinstance(plan, list) or not 1 <= len(plan) <= 6:
        return ["plan must have 1–6 steps"]
    errors = []
    for j, step in enumerate(plan):
        if not isinstance(step, dict):
            errors.append(f"step {j+1}: not an object")
            continue
        q, deps = step.get("q"), step.get("deps")
        if not isinstance(q, str) or not q.strip():
            errors.append(f"step {j+1}: empty query")
            continue
        if (not isinstance(deps, list) or any(type(d) is not int or not 0 <= d < j for d in deps)
                or len(set(deps)) != len(deps)):
            errors.append(f"step {j+1}: invalid dependencies")
            continue
        refs = {int(x)-1 for x in re.findall(r"#(\d+)", q)}
        if refs != set(deps):
            errors.append(f"step {j+1}: dependency/reference mismatch")
        if step.get("type") not in core.TYPE_OK:
            errors.append(f"step {j+1}: unknown type")
    return errors


def safe_plan(plan, question):
    """Do not silently execute dangling/forward references."""
    errors = validate_plan(plan)
    if errors:
        return [{"q": question, "deps": [], "type": core.guess_type(question)}], errors
    return plan, []


def ranked_ids(scores, k):
    """Stable top-k, including ties at the selection boundary."""
    return np.argsort(-np.asarray(scores), kind="stable")[:max(0, k)].tolist()


class RibbonIndex:
    def __init__(self, mem):
        self.mem = mem
        self.anchors = []
        self.by_alias = []
        self.emb = np.asarray(mem.emb, dtype=np.float32)
        for pid, p in enumerate(mem.P):
            mentions = []
            index = defaultdict(list)
            for dart in p["darts"]:
                entity = dart["e"]
                aliases = tuple(dict.fromkeys([entity, *dart.get("es", [])]))
                a = Anchor(entity, pid, int(dart["pos"]), dart.get("type", "MISC"), aliases)
                mentions.append(a)
                for alias in aliases:
                    index[alias].append(a)
            self.anchors.append(tuple(mentions))
            self.by_alias.append(index)

    def name(self, anchor):
        return self.mem.name(anchor.entity)

    def disk(self, anchor, expand=True):
        out = set()
        for alias in anchor.aliases:
            out.update(self.mem.orbit(alias, expand))
        return out

    def mentions(self, pid, anchor):
        return tuple(dict.fromkeys(m for alias in anchor.aliases for m in self.by_alias[pid].get(alias, ())))

    def positions(self, pid, anchor):
        found = self.mentions(pid, anchor)
        if found:
            return [m.pos for m in found]
        return self.mem.positions(pid, anchor.entity)

    def window(self, pid, positions, radius=34):
        """Bounded anchored text window. Token coordinates are from ingestion."""
        p = self.mem.P[pid]
        toks = p["tok"]
        if not positions:
            return p["title"] + ". " + p["text"][:1200]
        # Merge overlapping local intervals; don't fabricate adjacency.
        spans = []
        for pos in sorted(set(positions)):
            a, b = max(1, pos-radius), min(len(toks), pos+radius+1)
            if b <= a:
                continue
            if spans and a <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(spans[-1][1], b))
            else:
                spans.append((a,b))
        chunks = [" ".join(str(t) for t in toks[a:b]) for a,b in spans]
        return p["title"] + ". " + " [separate excerpt] ".join(chunks)

    def identity_potential(self, src, candidate, cfg):
        # Unknown types are neutral. Same-name homonyms are still ambiguous.
        matched = src.typ == candidate.typ or "MISC" in (src.typ, candidate.typ)
        type_weight = 1. if matched else cfg.sigma_cross
        alias_weight = 1. if src.entity == candidate.entity else .87
        if src.pid == candidate.pid:
            context_weight = 1.
        else:
            def terms(a):
                stop = set(core.STOP) | set(core.tokenize(self.name(a)))
                return {t for t in core.tokenize(self.window(a.pid, [a.pos], 22))
                        if len(t)>2 and t not in stop}
            aa, bb = terms(src), terms(candidate)
            jac = len(aa & bb) / max(1, len(aa | bb))
            # Context is a soft signal: correct cross-document mentions often
            # appear in genuinely different contexts.
            context_weight = 1. - cfg.sigma_context_weight + cfg.sigma_context_weight * jac
        return math.log(max(1e-8, type_weight * alias_weight * context_weight))


def _dist(a, b, default=25):
    if not a or not b:
        return default
    return min(default, min(abs(x-y) for x in a for y in b))


class WitnessEngine:
    def __init__(self, index: RibbonIndex, vectors: Callable, cfg: Config, reranker=None):
        self.idx, self.mem, self.vectors, self.cfg = index, index.mem, vectors, cfg
        self.reranker = reranker
        self.stats = Counter()
        self.pool = set()
        self._query_scores = {}
        self._edges = {}
        self._rank_cache = {}
        self.backward = {}

    def query_scores(self, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in self._query_scores))
        if missing:
            vec = self.vectors(missing)
            if vec.shape != (len(missing), self.idx.emb.shape[1]) or not np.isfinite(vec).all():
                raise ValueError("Query embedding shape/finite mismatch")
            matrix = self.idx.emb @ vec.T
            self._query_scores.update(zip(missing, matrix.T.copy()))
            self.stats["query_vectors"] += len(missing)
            self.stats["dense_scores"] += len(missing) * len(self.mem.P)

    def filled(self, step, inputs):
        return core.fill(step["q"], {d:self.idx.name(a) for d,a in zip(step["deps"], inputs)})

    def _pool(self, step, inputs, cos, consts):
        cfg, mem = self.cfg, self.mem
        first = not inputs
        structural = set()
        def clipped(ids):
            return sorted(ids, key=lambda p:(-float(cos[p]),p))[:cfg.orbit_cap]
        if first:
            for c in consts:
                structural.update(clipped(mem.orbit(c, True)))
            dense = ranked_ids(cos, cfg.dense_first)
        else:
            for a in inputs:
                structural.update(clipped(self.idx.disk(a)))
            dense = ranked_ids(cos, cfg.dense_hop)
            if cfg.sigma_adaptive:
                # Dense fallback depends only on observed connectivity/relevance,
                # never on the gold bridge or gold passage.
                joined = [p for p in structural if all(self.idx.positions(p,a) for a in inputs)]
                best_local = max((float(cos[p]) for p in joined), default=-1.)
                best_dense = float(np.max(cos))
                if len(joined) < cfg.sigma_min_local or best_dense-best_local > cfg.sigma_margin:
                    dense = ranked_ids(cos,cfg.sigma_rescue)
                    self.stats["sigma_rescues"] += 1
                else:
                    dense = dense[:2]
        pool = sorted(structural | set(dense))
        self.pool.update(pool)
        self.stats["pool_volume"] += len(pool)
        self.stats["pool_calls"] += 1
        self.stats["structural_pool_volume"] += len(structural)
        self.stats["dense_only_volume"] += len(set(dense)-structural)
        return pool

    def _raw_edges(self, j, step, inputs, terminal, cos, query):
        cfg, idx, mem = self.cfg, self.idx, self.mem
        consts = mem.constants_in(re.sub(r"#\d+", " ", step["q"]))
        exclude = set(consts) | {a for u in inputs for a in u.aliases}
        names = set(t for u in inputs for t in core.tokenize(idx.name(u)))
        names.update(t for c in consts for t in core.tokenize(mem.name(c)))
        cues = set(core.tokenize(re.sub(r"#\d+", " ", step["q"]))) - set(core.STOP) - names
        cues = {t for t in cues if len(t)>2}
        edges = []
        target_types = core.TYPE_OK.get(step["type"])
        for pid in self._pool(step, inputs, cos, consts):
            p = mem.P[pid]
            per_src = [idx.positions(pid, a) for a in inputs]
            source_pos = [x for xs in per_src for x in xs]
            source_pos += [x for c in consts for x in mem.positions(pid,c)]
            cue_pos = [i for i,t in enumerate(p["tok"]) if t in cues]
            # Penalize missing dependencies individually even if another source is present.
            continuity = sum(math.log(.55) for xs in per_src if not xs)
            if cfg.sigma_typed:
                for src, positions in zip(inputs,per_src):
                    local = idx.mentions(pid, src)
                    if local:
                        continuity += max(idx.identity_potential(src,m,cfg) for m in local)
                    elif positions:
                        continuity += math.log(.75)  # lexical match, uncertain identity
            rel = cfg.beta*(float(cos[pid])-1.)
            outputs = [None] if terminal else [
                a for a in idx.anchors[pid] if not set(a.aliases)&exclude]
            for output in outputs:
                if output is None:
                    tau_score = -.06*_dist(source_pos,cue_pos) if source_pos and cue_pos else (
                        -.06*25 if (inputs or consts) and not source_pos else 0.)
                    type_score = 0.
                else:
                    vpos = [output.pos]
                    du = _dist(vpos,source_pos)
                    dc = _dist(vpos,cue_pos)
                    if cfg.tau_mode in ("lexical","vector","contextual"):
                        # Missing lexical keywords are unknown, not a distance of 25.
                        tau_score = -.025*du if source_pos else 0.
                        if cue_pos:
                            tau_score -= .045*dc
                    else:
                        tau_score = -.03*du-.06*dc
                    type_score = 0. if target_types is None or output.typ in target_types else math.log(cfg.type_floor)
                components = (("relevance",rel),("tau",tau_score),("type",type_score),("sigma",continuity))
                edges.append(Edge(j,pid,inputs,output,query,sum(v for _,v in components),components))
        self.stats["edges_scored"] += len(edges)
        return sorted(edges,key=lambda e:(-e.score,e.pid,e.output.entity if e.output else "",
                                           e.output.pos if e.output else -1))

    def _shortlist(self, edges, n):
        # Do not spend all candidate slots on repeated mentions of one name.
        result, counts = [], Counter()
        for e in edges:
            key = e.output.entity if e.output else e.pid
            if counts[key] >= self.cfg.histories:
                continue
            counts[key] += 1
            result.append(e)
            if len(result) >= n:
                break
        return result

    def _contextual(self, groups):
        if self.cfg.tau_mode=="contextual" and self.reranker is None:
            raise RuntimeError("Contextual tau requires a configured local reranker")
        pending, pairs = [], []
        for key, edges in groups.items():
            for edge in self._shortlist(edges,self.cfg.tau_shortlist):
                positions = [pos for a in edge.inputs for pos in self.idx.positions(edge.pid,a)]
                if edge.output:
                    positions.append(edge.output.pos)
                text = self.idx.window(edge.pid,positions)
                q = edge.query
                if edge.output:
                    q += " Candidate answer: " + self.idx.name(edge.output)
                pair = (q,text)
                if pair not in self._rank_cache:
                    pairs.append(pair)
                pending.append((key,edge,pair))
        unique = list(dict.fromkeys(pairs))
        if unique:
            if self.cfg.tau_mode=="vector":
                queries=list(dict.fromkeys(q for q,p in unique))
                docs=list(dict.fromkeys(p for q,p in unique))
                qvec=dict(zip(queries,self.vectors(queries)))
                dvec=dict(zip(docs,self.vectors(docs,document=True)))
                values=np.asarray([float(qvec[q]@dvec[p]) for q,p in unique])
                self.stats["tau_local_vectors"]+=len(queries)+len(docs)
            else:
                values = self.reranker(unique)
            if len(values)!=len(unique) or not np.isfinite(values).all():
                raise ValueError("Invalid local reranker scores")
            self._rank_cache.update(zip(unique,map(float,values)))
            self.stats["rerank_pairs"] += len(unique)
        output = defaultdict(list)
        for key, edge, pair in pending:
            # Log-sigmoid, clipped to prevent a relevance ranker acting as a hard verifier.
            if self.cfg.tau_mode=="vector":
                bonus=self.cfg.tau_weight*(float(np.clip(self._rank_cache[pair],-1.,1.))-1.)
            else:
                v = float(np.clip(self._rank_cache[pair],-8.,8.))
                potential = -math.log1p(math.exp(-v))
                bonus = self.cfg.tau_weight * max(-2.,potential)
            output[key].append(replace(edge,score=edge.score+bonus,
                                       components=edge.components+(("tau_context",bonus),)))
        # Every shortlisted candidate receives the same kind of score.
        return {k:sorted(es,key=lambda e:(-e.score,e.pid,e.output.entity if e.output else "",
                                           e.output.pos if e.output else -1)) for k,es in output.items()}

    def signature(self, plan, state):
        """Live bindings + resolved sink evidence for joint branch execution."""
        n = len(state.edges)
        live = {d for later in plan[n:] for d in later["deps"] if d<n}
        sinks = set(core.sinks(plan))
        return tuple((j,state.edges[j].output.entity) for j in sorted(live)
                     if state.edges[j].output is not None) + tuple(
            (j,"sink",state.edges[j].pid) for j in sorted(sinks) if j<n)

    def _trim(self, states, plan, width, suffix=None):
        # First reserve some forward-only states; the backward estimate is
        # approximate and must not eliminate unexplored identities.
        ordered = sorted(states,key=lambda s:(-s.score,repr(s.key)))
        if not ordered:
            return []
        complete = len(ordered[0].edges)==len(plan)
        if complete:
            unique = {}
            for w in ordered:
                unique.setdefault(w.key,w)
            return list(unique.values())[:self.cfg.max_witnesses]
        counts, selected, seen = Counter(), [], set()
        def add(xs, quota):
            if quota <= 0 or len(selected) >= width:
                return
            target = min(width, len(selected)+quota)
            for state in xs:
                sig = self.signature(plan,state)
                if state.key in seen or counts[sig]>=self.cfg.histories:
                    continue
                seen.add(state.key)
                selected.append(state)
                counts[sig]+=1
                if len(selected)>=target:
                    break
        if suffix:
            layer = len(ordered[0].edges)
            hints = suffix.get(layer,{})
            if hints:
                med = float(np.median(list(hints.values())))
                reranked = sorted(ordered,key=lambda s:(
                    -(s.score+self.cfg.meet_weight*hints.get(self.signature(plan,s), med)), repr(s.key)))
                add(reranked,max(1,width*2//3))
        add(ordered,width-len(selected))
        return selected

    def _pass(self, plan, width, edge_limit, feedback, suffix=None):
        states = [Witness()]
        sinks = set(core.sinks(plan))
        for j, step in enumerate(plan):
            input_groups = {}
            for state in states:
                inputs = tuple(state.edges[d].output for d in step["deps"])
                if any(a is None for a in inputs):
                    raise ValueError("A dependent step cannot consume an unresolved terminal")
                key = tuple(a.key for a in inputs)
                input_groups[key] = inputs
            self.query_scores([self.filled(step,x) for x in input_groups.values()])
            missing = {}
            for key, inputs in input_groups.items():
                cache_key = (j,key)
                if cache_key not in self._edges:
                    q = self.filled(step,inputs)
                    missing[cache_key] = self._raw_edges(j,step,inputs,j in sinks,
                                                        self._query_scores[q],q)
            if missing and self.cfg.tau_mode in ("vector","contextual"):
                missing = self._contextual(missing)
            self._edges.update(missing)
            new = []
            for state in states:
                key = tuple(state.edges[d].output.key for d in step["deps"])
                edges = self._edges.get((j,key), [])
                # Re-rank the whole retained candidate pool after feedback.
                if feedback:
                    edges = sorted(edges,key=lambda e:(-(e.score+feedback.get(e.key,0.)),repr(e.key)))
                for edge in self._shortlist(edges,edge_limit):
                    new.append(state.append(edge,feedback.get(edge.key,0.)))
            self.stats["states_expanded"] += len(states)
            self.stats["states_generated"] += len(new)
            if not new:
                self.stats["dead_end_at"] = j+1
                return states
            states = self._trim(new,plan,width,suffix)
            self.stats["states_kept"] += len(states)
        return sorted(states,key=lambda s:(-s.score,repr(s.key)))

    def search(self, plan, meet=False, feedback=None):
        feedback = feedback or {}
        if not meet:
            return self._pass(plan,self.cfg.beam,self.cfg.per_source,feedback)
        # Broad discovery with modest transition breadth -> backward suffix
        # messages -> focused re-expansion with deeper transition breadth.
        found = self._pass(plan,self.cfg.meet_discovery,self.cfg.meet_edges,feedback)
        suffix = defaultdict(dict)
        for w in found:
            if len(w.edges)!=len(plan):
                continue
            prefix = Witness()
            for j,edge in enumerate(w.edges[:-1]):
                prefix = prefix.append(edge,feedback.get(edge.key,0.))
                key = self.signature(plan,prefix)
                val = w.score-prefix.score
                suffix[j+1][key] = max(suffix[j+1].get(key,-math.inf),val)
        self.backward = dict(suffix)
        self.stats["backward_states"] += sum(map(len,suffix.values()))
        focused = self._pass(plan,self.cfg.beam,self.cfg.per_source,feedback,suffix)
        unique = {w.key:w for w in found+focused}
        # Keep discovery witnesses as a reserve and don't discard a better known path.
        return sorted(unique.values(),key=lambda w:(-len(w.edges),-w.score,repr(w.key)))[:self.cfg.max_witnesses]

    def select(self, question, witnesses, reserve=()):
        cfg = self.cfg
        choices = sorted(witnesses,key=lambda w:(-len(w.edges),-w.score,repr(w.key)))
        ctx, chars = [], 0
        def add_bundle(pids):
            nonlocal chars
            new = [p for p in dict.fromkeys(pids) if p not in ctx]
            cost = sum(len(self.mem.P[p]["title"])+len(self.mem.P[p]["text"])+32 for p in new)
            if len(ctx)+len(new)>cfg.context_k or chars+cost>cfg.context_chars:
                return False
            ctx.extend(new)
            chars+=cost
            return True
        if choices:
            if not add_bundle(choices[0].pids):
                for p in choices[0].pids:
                    add_bundle([p])
        # Complete alternatives are preferred; reserve the pre-verifier witness
        # before inserting disconnected dense fillers.
        for w in list(reserve)[:1]+choices[1:]:
            add_bundle(w.pids)
        for w in choices:
            if len(ctx)>=cfg.context_k:
                break
            for p in w.pids:
                add_bundle([p])
        self.query_scores([question])
        for p in ranked_ids(self._query_scores[question],max(30,cfg.context_k*3)):
            if len(ctx)>=cfg.context_k:
                break
            add_bundle([p])
        if not ctx:
            # Very long single passage: allow one raw source rather than return nothing.
            ctx=[ranked_ids(self._query_scores[question],1)[0]]
        return ctx


def refutation_key(edge):
    return edge.key


def normalize_verdict(raw, passage, edge, mem):
    """A supported/contradicted status requires a grounded contiguous span."""
    state = str(raw.get("status","")).lower().strip()
    quote = str(raw.get("quote","") or "").strip()
    answer = str(raw.get("answer","") or "").strip()
    span = locate(passage,quote)
    if span is None or not quote:
        state = "indeterminate"
    if state=="supported":
        answer_span = locate(passage,answer)
        if answer_span is None:
            state = "indeterminate"
        elif edge.output:
            aliases = {norm(mem.name(a)) for a in edge.output.aliases}
            aliases.update(norm(a) for a in edge.output.aliases)
            if norm(answer) not in aliases and norm(answer)!=norm(mem.name(edge.output.entity)):
                state = "indeterminate"
    if state not in ("supported","contradicted"):
        state = "indeterminate"
    return {"status":state,"answer":answer if state=="supported" else "",
            "quote":quote if span else "", "span":span}


def choose_verification(witnesses, seen, margin=2.5):
    """Inspect a disputed transition in high-scoring complete witnesses."""
    top = witnesses[:8]
    if len(top)<2:
        return None
    if top[0].score-top[1].score>margin:
        return None
    scores = np.asarray([w.score for w in top],dtype=np.float64)
    weights = np.exp(np.clip(scores-scores.max(),-40,0))
    weights /= weights.sum()
    mass, representatives, alternatives = defaultdict(float),{},defaultdict(set)
    for w, weight in zip(top,weights):
        for e in w.edges:
            mass[e.key] += float(weight)
            representatives[e.key] = e
            alternatives[e.step].add(e.key)
    keys = [k for k in mass if k not in seen and len(alternatives[representatives[k].step])>1]
    if not keys:
        return None
    # Prefer disputed, consequential transitions; shared uncertain middle hops
    # still receive a nonzero priority when no rival was generated.
    def priority(k):
        e=representatives[k]
        p=mass[k]
        dispute=p*(1-p) if len(alternatives[e.step])>1 else .05*p
        return (dispute+.03*p, p, -e.step, repr(k))
    return representatives[max(keys,key=priority)]


def refine(engine, plan, verify):
    initial = engine.search(plan)
    current = initial
    feedback, seen, trace = {}, set(), []
    for _ in range(engine.cfg.verify_budget):
        edge = choose_verification(current,seen,engine.cfg.verify_margin)
        if edge is None:
            break
        seen.add(edge.key)
        raw = verify(edge)
        verdict = normalize_verdict(raw,engine.mem.P[edge.pid],edge,engine.mem)
        status = verdict["status"]
        update = (engine.cfg.verify_bonus if status=="supported" else
                  -engine.cfg.verify_penalty if status=="contradicted" else 0.)
        feedback[edge.key] = update
        trace.append({"edge":edge.key,"step":edge.step,"pid":edge.pid,"query":edge.query,
                      "proposed":engine.mem.name(edge.output.entity) if edge.output else None,
                      **verdict,"adjustment":update})
        if update:
            rerun = engine.search(plan,feedback=feedback)
            old = [Witness(w.edges,sum(e.score+feedback.get(e.key,0.) for e in w.edges)) for w in current]
            pool = {w.key:w for w in old+rerun}
            current = sorted(pool.values(),key=lambda w:(-len(w.edges),-w.score,repr(w.key)))[:engine.cfg.max_witnesses]
    # Only facts attached to the top selected witness can be passed to the reader.
    chosen = {e.key for e in current[0].edges} if current else set()
    facts = [(r["pid"],r["query"]+" -> "+r["answer"]) for r in trace
             if r["status"]=="supported" and r["edge"] in chosen]
    return current,initial,trace,facts


def serialize_witness(w, mem):
    return {"score":w.score,"pids":list(w.pids),"edges":[
        {"step":e.step,"pid":e.pid,"score":e.score,"input":[
            {"entity":a.entity,"name":mem.name(a.entity),"pid":a.pid,"pos":a.pos,"type":a.typ}
            for a in e.inputs],"output":({"entity":e.output.entity,"name":mem.name(e.output.entity),
                "pid":e.output.pid,"pos":e.output.pos,"type":e.output.typ} if e.output else None),
         "query":e.query,"components":dict(e.components)}
        for e in w.edges]}

"""Query-local typed ribbons and counterexample-guided witness search.

No relation triples are written at ingestion. The original discourse and its
dart positions remain immutable. Costs are ranking potentials, not calibrated
probabilities; certification is local to the current question.
"""
from collections import Counter, defaultdict
from dataclasses import replace
import math
import re

from .compat import core, locate, norm
from .orbit_next import Config, Edge, RibbonIndex, WitnessEngine, _dist, serialize_witness


class TypedRibbon(RibbonIndex):
    """Legacy disks are access hypotheses; type evidence lives at each dart."""
    def __init__(self, mem):
        super().__init__(mem)
        self.types = defaultdict(Counter)
        for mentions in self.anchors:
            for a in mentions:
                if a.typ != 'MISC':
                    self.types[a.entity][a.typ] += 1

    def type_weight(self, a, expected, floor=.2):
        if expected == 'ANY':
            return 1.0
        allowed = core.TYPE_OK[expected] - {'MISC'}
        counts = self.types[a.entity]
        # Empirical disk type frequency is deliberately a weak prior. Unknown
        # dart types borrow it; an observed type is never overwritten by it.
        prior = (sum(counts[t] for t in allowed)+1)/(sum(counts.values())+2)
        local = prior if a.typ == 'MISC' else float(a.typ in allowed)
        return floor + (1-floor)*(.85*local + .15*prior)

    def identity_potential(self, src, candidate, cfg):
        # Wrong NER tag is not proof of a different referent. A crossing is
        # permitted at a cost; contextual lexical overlap supplies weak help.
        return super().identity_potential(src, candidate, cfg)


class LocalEngine(WitnessEngine):
    """Bounded beam over witnesses, including explicit query-local vetoes."""
    def __init__(self, index, vectors, cfg):
        super().__init__(index, vectors, cfg)
        self.blocked = set()

    def _shortlist(self, edges, n):
        return super()._shortlist((e for e in edges if e.key not in self.blocked), n)

    def _raw_edges(self, j, step, inputs, terminal, cos, query):
        cfg, idx, mem = self.cfg, self.idx, self.mem
        consts = mem.constants_in(re.sub(r'#\d+', ' ', step['q']))
        excluded = set(consts) | {alias for a in inputs for alias in a.aliases}
        names = {t for c in consts for t in core.tokenize(mem.name(c))}
        names |= {t for a in inputs for t in core.tokenize(idx.name(a))}
        cues = {t for t in core.tokenize(re.sub(r'#\d+', ' ', step['q']))
                if len(t)>2 and t not in core.STOP and t not in names}
        edges = []
        for pid in self._pool(step, inputs, cos, consts):
            p = mem.P[pid]
            source_groups = [idx.mentions(pid, a) for a in inputs]
            positions = [idx.positions(pid, a) for a in inputs]
            root_pos = [pos for c in consts for pos in mem.positions(pid, c)]
            cue_pos = [i for i,t in enumerate(p['tok']) if t in cues]
            # -1 is a query-independent reference for cosine; the additive
            # constant is equal across equal-length paths (not per-parent max).
            rel = cfg.beta*(float(cos[pid])-1.)
            outputs = [None] if terminal else [a for a in idx.anchors[pid]
                        if not set(a.aliases)&excluded]
            for out in outputs:
                target = [out.pos] if out is not None else cue_pos
                continuity, tau = 0., 0.
                for src, candidates, pos in zip(inputs, source_groups, positions):
                    if candidates:
                        # Jointly choose the local occurrence used for identity
                        # and distance, rather than taking incompatible maxima.
                        continuity += max(idx.identity_potential(src, a, cfg)
                                          -(.03 if out else .06)*_dist([a.pos],target)
                                          if target else idx.identity_potential(src,a,cfg)
                                          for a in candidates)
                    elif pos:
                        continuity += math.log(.75)-(.03 if out else .06)*_dist(pos,target) if target else math.log(.75)
                    else:
                        continuity += math.log(.35)  # missing-dart rescue
                if consts:
                    if root_pos and target:
                        tau -= (.03 if out else .06)*_dist(root_pos,target)
                    elif not root_pos:
                        continuity += math.log(.55)
                if out is not None and cue_pos:
                    tau -= .06*_dist([out.pos],cue_pos)
                # Unseen cue synonyms are neutral, not evidence of a bad hop.
                typ = math.log(idx.type_weight(out,step['type'],cfg.type_floor)) if out else 0.
                parts = (('relevance',rel),('tau',tau),('type',typ),('sigma',continuity))
                edges.append(Edge(j,pid,inputs,out,query,sum(v for _,v in parts),parts))
        self.stats['edges_scored'] += len(edges)
        return sorted(edges,key=lambda e:(-e.score,repr(e.key)))


def grounded_verdict(raw, edge, index):
    """Only exact source spans can support a certificate or hard veto."""
    p = index.mem.P[edge.pid]
    status = raw.get('status','indeterminate')
    quote = str(raw.get('quote') or '').strip()
    answer = str(raw.get('answer') or '').strip()
    reason = str(raw.get('reason') or '')
    span = locate(p,quote)
    ans_span = locate(p,answer)
    if status == 'supported':
        if not span or not ans_span or not locate({'text':quote,'title':''},answer):
            status = 'indeterminate'
        elif edge.output is not None:
            aliases = {norm(index.mem.name(a)) for a in edge.output.aliases}
            aliases |= {norm(a) for a in edge.output.aliases}
            if norm(answer) not in aliases:
                status = 'indeterminate'
    elif status == 'contradicted':
        if not span or reason not in ('wrong_relation','different_entity','wrong_answer'):
            status = 'indeterminate'
    else:
        status = 'indeterminate'
    return dict(status=status, reason=reason, answer=answer if status=='supported' else '',
                quote=quote if span else '', span=span,
                answer_span=ans_span if status=='supported' else None)


def reflect(engine, plan, verify, budget):
    """Certify the leading *complete* path in dependency order, then re-search.

    An explicit evidence-backed contradiction vetoes only this exact
    transition, not all occurrences of its name. Indeterminate evidence is
    demoted, never declared false. No durable memory changes are made.
    """
    initial = engine.search(plan)
    feedback, verdicts, trace = {}, {}, []
    current = initial
    for _ in range(budget):
        if not current or len(current[0].edges)!=len(plan):
            break
        best = current[0]
        edge = next((e for e in best.edges if e.key not in verdicts),None)
        if edge is None:
            # Stop if all leading edges have been inspected, even if some
            # remained indeterminate. Do not waste the budget repeating them.
            break
        verdict = grounded_verdict(verify(edge),edge,engine.idx)
        verdicts[edge.key] = verdict
        state = verdict['status']
        if state == 'contradicted':
            engine.blocked.add(edge.key)
        else:
            feedback[edge.key] = .7 if state=='supported' else -.8
        trace.append(dict(step=edge.step,pid=edge.pid,key=edge.key,query=edge.query,
                          proposed=engine.idx.name(edge.output) if edge.output else None,
                          **verdict))
        current = engine.search(plan,feedback=feedback)
    chosen = current[0] if current else None
    facts = []
    if chosen:
        for edge in chosen.edges:
            v = verdicts.get(edge.key,{})
            if v.get('status')=='supported':
                facts.append(dict(pid=edge.pid,step=edge.step,query=edge.query,answer=v['answer'],quote=v['quote']))
    cert = bool(chosen and len(chosen.edges)==len(plan) and all(
        verdicts.get(e.key,{}).get('status')=='supported' for e in chosen.edges))
    return current, dict(initial=[serialize_witness(w,engine.mem) for w in initial[:3]],
                         selected=[serialize_witness(w,engine.mem) for w in current[:3]],
                         certificates=facts,fully_certified=cert,trace=trace,
                         blocked_count=len(engine.blocked),pool=sorted(engine.pool),stats=dict(engine.stats))


def config(beam=10, context_k=5):
    return replace(Config(),beam=beam,histories=3,per_source=20,max_witnesses=24,
                   context_k=context_k,beta=20.,type_floor=.2,sigma_typed=True,
                   sigma_cross=.45,sigma_adaptive=True,context_chars=14000)

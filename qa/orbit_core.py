"""ORBIT core: Ribbon Memory, hop scoring, folded (orbit) search and the path-beam baseline.

Pure Python + numpy. Shared by the CPU diagnostics (cloud) and the GPU runner (Ollama).

Plan format: list of steps {"q": sub-question with #k refs (1-based), "deps": [k (0-based)], "type": T}
Sinks (steps nobody depends on) are answer steps: their table ranks passages, not entities,
because the answer is read from the text at certification.
"""
import json, math, re, collections, gzip, os
import numpy as np

STOP = set("""a an the of in on at to for from by with and or is was were are be been being as that this
which who whom whose what when where why how did does do has have had it its his her their they he she
i you we our your my me him them there here than then also into about after before during over under
between same one two first last name named called year years many much most more other another any
some each per via up out off""".split())

TYPE_OK = {"PER": {"PER"}, "LOC": {"LOC"}, "ORG": {"ORG", "LOC", "MISC"}, "DATE": {"DATE"},
           "NUM": {"NUM", "DATE"}, "WORK": {"WORK", "MISC", "ORG"},
           "ANY": {"PER", "LOC", "ORG", "MISC", "WORK"}}


REL_TYPES = [
    (("country", "located in", "location", "place of", "capital", "headquarters", "continent", "city", "where",
      "body of water", "mouth of", "territorial entity", "state", "county"), "LOC"),
    (("date", "inception", "year", "when", "time"), "DATE"),
    (("spouse", "father", "mother", "child", "sibling", "performer", "author", "director", "producer", "founded by",
      "creator", "composer", "screenwriter", "lyrics by", "cast member", "head of", "member of political", "employer of"), "PER"),
]


def guess_type(subq: str) -> str:
    s = subq.lower().strip()
    if ">>" in s:
        rel = s.split(">>", 1)[1]
        for keys, t in REL_TYPES:
            if any(k in rel for k in keys):
                return t
        return "ANY"
    if re.match(r"^(when|what year|in what year|which year|what date)", s) or " year " in s:
        return "DATE"
    if re.match(r"^(how many|how much|how long|how old)", s):
        return "NUM"
    if re.match(r"^(who|whom|whose)", s):
        return "PER"
    if re.match(r"^where", s):
        return "LOC"
    return "ANY"


def tokenize(s):
    return re.findall(r"\w+", s.lower())


def sinks(plan):
    used = {k for st in plan for k in st["deps"]}
    return [j for j in range(len(plan)) if j not in used]


class Memory:
    def __init__(self, mem_path, emb_path, norm_fn):
        if not os.path.exists(mem_path) and os.path.exists(mem_path + ".gz"):
            mem_path += ".gz"
        opener = gzip.open if mem_path.endswith(".gz") else open
        with opener(mem_path, "rt", encoding="utf-8") as f:
            M = json.load(f)
        self.P, self.E = M["passages"], M["entities"]
        self.emb = np.load(emb_path).astype(np.float32)
        self.norm = norm_fn
        self.disk = {e: v["passages"] for e, v in self.E.items()}
        self.pos = []
        for p in self.P:
            d = collections.defaultdict(list)
            for dt in p["darts"]:
                for x in dt.get("es", [dt["e"]]):
                    d[x].append(dt["pos"])
            self.pos.append(d)
            p["tok"] = p.get("lower_tokens") or ["<t>"] + tokenize(p["text"])
            p["ntok"] = tokenize(p["title"]) + ["|"] + tokenize(p["text"])
        self.const_ids = {e for e in self.E if len(e) > 2 and not e.isdigit()}
        self.tok_index = collections.defaultdict(set)
        for i, p in enumerate(self.P):
            for t in set(p["ntok"]):
                self.tok_index[t].add(i)

    def name(self, e):
        if e.startswith("str:"):
            return e[4:]
        return self.E.get(e, {}).get("name", e)

    def constants_in(self, text):
        toks = (" " + self.norm(text) + " ").split()
        found = []
        for L in range(min(8, len(toks)), 0, -1):
            for i in range(len(toks) - L + 1):
                c = " ".join(toks[i:i + L])
                if c in self.const_ids and not any(c in f for f in found):
                    if L == 1 and (c in STOP or len(c) < 4):
                        continue
                    found.append(c)
        return found

    def string_orbit(self, name):
        toks = tokenize(name)
        if not toks:
            return set()
        cand = set.intersection(*[self.tok_index.get(t, set()) for t in toks])
        L = len(toks)
        return {pid for pid in cand
                if any(self.P[pid]["ntok"][i:i + L] == toks for i in range(len(self.P[pid]["ntok"]) - L + 1))}

    def orbit(self, e, string_expand=False):
        """sigma-orbit of an identity: its disk, optionally widened at query time by string match."""
        if e.startswith("str:"):
            return self.string_orbit(e[4:])
        ps = set(self.disk.get(e, []))
        if string_expand:
            ps |= self.string_orbit(self.name(e))
        return ps

    def positions(self, pid, e):
        if not e.startswith("str:") and e in self.pos[pid]:
            return self.pos[pid][e]
        toks = tokenize(self.name(e))
        tk, L = self.P[pid]["tok"], len(toks)
        out = [i for i in range(len(tk) - L + 1) if tk[i:i + L] == toks] if L else []
        if not out and self.P[pid]["ntok"][:L] == toks:
            out = [0]                      # mentioned in the title
        return out


class Scorer:
    """Hop score s(v | p, u, q_j) = rel(p, q_j) * kappa_p(u, v, relation cues) * type(v)."""

    def __init__(self, mem, embed_fn, beta=20.0, alpha_u=0.03, alpha_c=0.06, type_soft=0.2,
                 d_default=25, top_dense=20, orbit_cap=60, string_expand=True, dense_hop=5):
        self.m, self.embed = mem, embed_fn
        self.beta, self.au, self.ac, self.ts = beta, alpha_u, alpha_c, type_soft
        self.d_default, self.top_dense, self.orbit_cap = d_default, top_dense, orbit_cap
        self.string_expand = string_expand
        self.dense_hop = dense_hop
        self._qcache = {}

    def first_pool(self, qv, consts):
        """Passages for a step with no dependencies: dense top-k plus the orbits of the question constants."""
        pids = set(self.dense(qv, self.top_dense))
        for c in consts:
            orb = self.m.orbit(c, self.string_expand)
            if len(orb) > self.orbit_cap:
                R0 = self.rel(orb, qv)
                orb = set(sorted(orb, key=lambda p: -R0[p])[: self.orbit_cap])
            pids |= orb
        return pids

    def hop_pool(self, u, qv):
        """Passages for a dependent step from source identity u: its sigma-orbit (+ a few dense
        passages for the filled sub-question, which tolerate missing darts; they pay the kappa penalty)."""
        orb = self.m.orbit(u, self.string_expand)
        if len(orb) > self.orbit_cap:
            R0 = self.rel(orb, qv)
            orb = set(sorted(orb, key=lambda p: -R0[p])[: self.orbit_cap])
        if self.dense_hop:
            orb = orb | set(self.dense(qv, self.dense_hop))
        return orb

    def qvec(self, text):
        if text not in self._qcache:
            self._qcache[text] = self.embed(text)
        return self._qcache[text]

    def cues(self, subq, exclude_names):
        ex = set(t for n in exclude_names for t in tokenize(n))
        return {t for t in tokenize(re.sub(r"#\d+", " ", subq)) if t not in STOP and t not in ex and len(t) > 2}

    def dist(self, A, B):
        return min((abs(a - b) for a in A for b in B), default=self.d_default)

    def kappa(self, pid, vpos, spos, cues):
        cue_pos = [i for i, t in enumerate(self.m.P[pid]["tok"]) if t in cues] if cues else []
        du = min(self.dist(vpos, spos), self.d_default) if spos else self.d_default
        dc = min(self.dist(vpos, cue_pos), self.d_default) if cue_pos else self.d_default
        return math.exp(-self.au * du - self.ac * dc)

    def final_kappa(self, pid, spos, cues):
        if not spos:
            return math.exp(-self.ac * self.d_default)
        cue_pos = [i for i, t in enumerate(self.m.P[pid]["tok"]) if t in cues] if cues else []
        if not cue_pos:
            return 1.0
        return math.exp(-self.ac * min(self.dist(spos, cue_pos), self.d_default))

    def candidates(self, pid, etype, exclude):
        ok = TYPE_OK.get(etype)
        out, tw = collections.defaultdict(list), {}
        for dt in self.m.P[pid]["darts"]:
            e = dt["e"]
            if any(x in exclude for x in dt.get("es", [e])):
                continue
            out[e].append(dt["pos"])
            tw[e] = max(tw.get(e, 0), 1.0 if (ok is None or dt["type"] in ok) else self.ts)
        return {e: (ps, tw[e]) for e, ps in out.items()}

    def rel(self, pids, qv):
        pl = list(pids)
        if not pl:
            return {}
        return dict(zip(pl, (self.m.emb[pl] @ qv).tolist()))

    def dense(self, qv, k):
        cos = self.m.emb @ qv
        return [int(i) for i in np.argpartition(-cos, k)[:k]]


def fill(subq, names):
    """Replace #k (1-based) by the bound name of step k-1."""
    return re.sub(r"#(\d+)", lambda mt: names.get(int(mt.group(1)) - 1, ""), subq).strip()


class FoldedSearch:
    """Orbit search: one score per identity per step; paths reaching the same identity are merged.

    fixed: {step: (identity, pid, name)} certified bindings that later rounds must respect.
    refuted: set of (step, source identity tuple, pid) counterexamples from certification.
    """

    def __init__(self, scorer, frontier=20):
        self.s, self.M = scorer, frontier
        self.refuted = set()
        self.fixed = {}

    def frontier(self, table, k=None):
        return sorted(table.items(), key=lambda kv: -kv[1][0])[: (k or self.M)]

    def run(self, plan):
        sc, m = self.s, self.s.m
        fin = set(sinks(plan))
        tables = []
        for j, st in enumerate(plan):
            if j in self.fixed:
                e, pid, nm = self.fixed[j]
                prev = 1.0
                for k in st["deps"]:
                    prev *= tables[k][self.fixed[k][0]][0] if k in self.fixed else 1.0
                tables.append({e: (prev, (tuple(self.fixed[k][0] for k in st["deps"]) or ("const",), pid))})
                continue
            consts = m.constants_in(re.sub(r"#\d+", " ", st["q"]))
            table = {}
            if not st["deps"]:
                qv = sc.qvec(st["q"])
                pids = sc.first_pool(qv, consts)
                R = sc.rel(pids, qv)
                cmax = max(R.values(), default=0)
                cues = sc.cues(st["q"], [m.name(c) for c in consts])
                for pid in pids:
                    if (j, ("const",), pid) in self.refuted:
                        continue
                    spos = [p for c in consts for p in m.positions(pid, c)]
                    self._score_passage(table, j, pid, math.exp(sc.beta * (R[pid] - cmax)), 1.0,
                                        ("const",), spos, set(consts), cues, st, j in fin)
            else:
                fronts = [self.frontier(tables[k]) for k in st["deps"]]
                k0 = st["deps"][0]
                work = []
                for u, (mu, _) in fronts[0]:
                    names = {k0: m.name(u)}
                    qtxt = fill(st["q"], names)
                    qv = sc.qvec(qtxt)
                    orb = sc.hop_pool(u, qv)
                    R = sc.rel(orb, qv)
                    work.append((u, mu, orb, R, qtxt))
                cmax = max((max(R.values()) for *_, R, _ in work if R), default=0)
                for u, mu, orb, R, qtxt in work:
                    for pid in orb:
                        src, mult, ok = (u,), mu, True
                        for fr in fronts[1:]:      # convergent step: the passage should hold the other branch too
                            best = max(((s_, e2) for e2, (s_, _) in fr if m.positions(pid, e2)), default=None)
                            if best is None:       # soft constraint: missing co-mention pays the kappa penalty
                                if not fr:
                                    ok = False
                                    break
                                best = (fr[0][1][0] * math.exp(-sc.au * sc.d_default), fr[0][0])
                            mult *= best[0]
                            src += (best[1],)
                        if not ok or (j, src, pid) in self.refuted:
                            continue
                        spos = [p for s_ in src for p in m.positions(pid, s_)]
                        cues = sc.cues(qtxt, [m.name(x) for x in src] + [m.name(c) for c in consts])
                        self._score_passage(table, j, pid, math.exp(sc.beta * (R[pid] - cmax)), mult, src,
                                            spos, set(src) | set(consts), cues, st, j in fin)
            tables.append(table)
        return tables

    def _score_passage(self, table, j, pid, r, mult, src, spos, exclude, cues, st, final):
        sc = self.s
        if final:
            key = ("P", pid)
            score = mult * r * sc.final_kappa(pid, spos, cues)
            if key not in table or table[key][0] < score:
                table[key] = (score, (src, pid))
            return
        for v, (vpos, tw) in sc.candidates(pid, st.get("type", "ANY"), exclude).items():
            score = mult * r * sc.kappa(pid, vpos, spos, cues) * tw
            if v not in table or table[v][0] < score:
                table[v] = (score, (src, pid))

    def chain(self, tables, plan, sink, key):
        """Unfold one entry back to the constants: list of (step, pid, src, binding)."""
        out = []

        def back(j, k):
            score, (src, pid) = tables[j][k]
            for i, d in enumerate(plan[j]["deps"]):
                if i < len(src) and src[i] in tables[d]:
                    back(d, src[i])
            out.append((j, pid, src, k))
        back(sink, key)
        return out


class PathBeam(FoldedSearch):
    """Baseline: beam over whole paths (no state merging), same scorer and budget. Chains only."""

    def run_paths(self, plan):
        sc, m = self.s, self.s.m
        n = len(plan)
        beams = [[(1.0, [])]]
        for j, st in enumerate(plan):
            final = j == n - 1
            new = []
            if j in self.fixed:
                e, pid, _ = self.fixed[j]
                src = (beams[-1][0][1][-1][3],) if (st["deps"] and beams[-1] and beams[-1][0][1]) else ("const",)
                prev = beams[-1][0][0] if beams[-1] else 1.0
                prev_path = beams[-1][0][1] if beams[-1] else []
                beams.append([(prev, prev_path + [(j, pid, src, e)])])
                continue
            if not st["deps"]:
                consts = m.constants_in(re.sub(r"#\d+", " ", st["q"]))
                qv = sc.qvec(st["q"])
                pids = sc.first_pool(qv, consts)
                R = sc.rel(pids, qv)
                cmax = max(R.values(), default=0)
                cues = sc.cues(st["q"], [m.name(c) for c in consts])
                for pid in pids:
                    if (j, ("const",), pid) in self.refuted:
                        continue
                    r = math.exp(sc.beta * (R[pid] - cmax))
                    spos = [p for c in consts for p in m.positions(pid, c)]
                    if final:
                        new.append((r * sc.final_kappa(pid, spos, cues), [(j, pid, ("const",), ("P", pid))]))
                        continue
                    for v, (vpos, tw) in sc.candidates(pid, st.get("type", "ANY"), set(consts)).items():
                        new.append((r * sc.kappa(pid, vpos, spos, cues) * tw, [(j, pid, ("const",), v)]))
            else:
                work = []
                for score, path in beams[-1]:
                    u = path[-1][3]
                    qtxt = fill(st["q"], {st["deps"][0]: m.name(u)})
                    qv = sc.qvec(qtxt)
                    orb = sc.hop_pool(u, qv)
                    R = sc.rel(orb, qv)
                    work.append((score, path, u, orb, R, qtxt))
                cmax = max((max(R.values()) for *_, R, _ in work if R), default=0)
                consts = m.constants_in(re.sub(r"#\d+", " ", st["q"]))
                for score, path, u, orb, R, qtxt in work:
                    cues = sc.cues(qtxt, [m.name(u)] + [m.name(c) for c in consts])
                    for pid in orb:
                        if (j, (u,), pid) in self.refuted:
                            continue
                        r = math.exp(sc.beta * (R[pid] - cmax))
                        spos = m.positions(pid, u)
                        if final:
                            new.append((score * r * sc.final_kappa(pid, spos, cues), path + [(j, pid, (u,), ("P", pid))]))
                            continue
                        for v, (vpos, tw) in sc.candidates(pid, st.get("type", "ANY"), {u} | set(consts)).items():
                            new.append((score * r * sc.kappa(pid, vpos, spos, cues) * tw, path + [(j, pid, (u,), v)]))
            new.sort(key=lambda x: -x[0])
            beams.append(new[: self.M])
        return beams[1:]


class PathBeamRefine(PathBeam):
    """Path beam with the same certify-refute-research loop as ORBIT (isolates the effect of folding).
    tables[j] is the beam (list of (score, path)); keys are beam indices."""

    def run(self, plan):
        return self.run_paths(plan)

    def frontier(self, table, k=None):
        return [(i, (sc_, None)) for i, (sc_, _) in enumerate(table[: (k or self.M)])]

    def chain(self, tables, plan, sink, key):
        return tables[sink][key][1]

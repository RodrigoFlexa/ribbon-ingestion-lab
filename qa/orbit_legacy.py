from __future__ import annotations
import json,re,math,collections
import numpy as np
from .orbit_core import FoldedSearch,fill,sinks,guess_type,TYPE_OK
from .textnorm import norm

PLAN_SYS = """You decompose a multi-hop question into the smallest sequence of simple sub-questions, each answerable by ONE fact from ONE Wikipedia paragraph.
Rules:
- Refer to the answer of an earlier step with #1, #2, ... (1-based).
- "deps" lists the step numbers whose answers the sub-question uses.
- "type" is the expected answer type: PER (person), LOC (place), ORG (organisation, team, company, country-level group), DATE, NUM, WORK (book, film, song, album), ANY.
- For comparison questions (which came first / who is older / are both ...), make one independent chain per compared item; the final comparison is NOT a step.
- Keep entity names exactly as written in the question.
Return JSON: {"steps": [{"q": "...", "deps": [], "type": "..."}]}"""

PLAN_SHOTS = [
    ("Who is the spouse of the Green performer?",
     {"steps": [{"q": "Who performed Green?", "deps": [], "type": "PER"},
                {"q": "Who is the spouse of #1?", "deps": [1], "type": "PER"}]}),
    ("When was the institute that owned The Collegian founded?",
     {"steps": [{"q": "Which institute owned The Collegian?", "deps": [], "type": "ORG"},
                {"q": "When was #1 founded?", "deps": [1], "type": "DATE"}]}),
    ("What is the capital of the country where the director of Kandahar was born?",
     {"steps": [{"q": "Who directed Kandahar?", "deps": [], "type": "PER"},
                {"q": "In which country was #1 born?", "deps": [1], "type": "LOC"},
                {"q": "What is the capital of #2?", "deps": [2], "type": "LOC"}]}),
    ("Which film came out first, Blind Shaft or The Mask Of Fu Manchu?",
     {"steps": [{"q": "When did Blind Shaft come out?", "deps": [], "type": "DATE"},
                {"q": "When did The Mask Of Fu Manchu come out?", "deps": [], "type": "DATE"}]}),
    ("Who was born first, the director of Il Gaucho or the director of Shadow Run?",
     {"steps": [{"q": "Who directed Il Gaucho?", "deps": [], "type": "PER"},
                {"q": "When was #1 born?", "deps": [1], "type": "DATE"},
                {"q": "Who directed Shadow Run?", "deps": [], "type": "PER"},
                {"q": "When was #3 born?", "deps": [3], "type": "DATE"}]}),
    ("In what year did the team that Bruno plays for win the league in the country where Ana was born?",
     {"steps": [{"q": "Which team does Bruno play for?", "deps": [], "type": "ORG"},
                {"q": "In which country was Ana born?", "deps": [], "type": "LOC"},
                {"q": "In what year did #1 win the league in #2?", "deps": [1, 2], "type": "DATE"}]}),
]

VERIFY_SYS = """You check ONE step of a reasoning chain using ONLY the given passage.
Decide whether the passage itself states the answer to the question, for exactly the entities named in the question (not someone or something else with a similar name or role).
Return JSON: {"supported": true or false, "answer": "<shortest answer span copied from the passage, or empty>"}"""

READ_SYS = """Answer the question using the passages and the verified facts.
Reply with only the short answer (a name, date, number, place, or yes/no). No explanation."""

def make_plan(question, chat_json):
    msgs = [{"role": "system", "content": PLAN_SYS}]
    for q, p in PLAN_SHOTS:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(p)}]
    msgs.append({"role": "user", "content": question})
    out = chat_json(msgs, num_predict=300)
    steps = []
    for st in (out.get("steps") or [])[:5]:
        q = str(st.get("q", "")).strip()
        if not q:
            continue
        deps = sorted({int(d) - 1 for d in st.get("deps", []) if str(d).isdigit() and 0 < int(d) <= len(steps)})
        deps = sorted(set(deps) | {int(x) - 1 for x in re.findall(r"#(\d+)", q) if 0 < int(x) <= len(steps)})
        t = str(st.get("type", "ANY")).upper()
        steps.append({"q": q, "deps": deps, "type": t if t in TYPE_OK else guess_type(q)})
    if not steps:
        steps = [{"q": question, "deps": [], "type": guess_type(question)}]
    return steps

def verify(subq, passage, facts, chat_json):
    ftxt = "\n".join(f"- {f}" for f in facts) or "- (none)"
    msg = f"Known facts:\n{ftxt}\n\nPassage [{passage['title']}]: {passage['text']}\n\nQuestion: {subq}"
    out = chat_json([{"role": "system", "content": VERIFY_SYS}, {"role": "user", "content": msg}], num_predict=80)
    sup = out.get("supported")
    sup = sup is True or str(sup).lower() == "true"
    return sup, str(out.get("answer", "") or "").strip()

def read(question, passages, facts, chat):
    ctx = "\n\n".join(f"[{p['title']}] {p['text']}" for p in passages)
    ftxt = "\n".join(f"- {f}" for f in facts)
    msg = f"Passages:\n{ctx}\n\nVerified facts:\n{ftxt or '- (none)'}\n\nQuestion: {question}\nShort answer:"
    return chat([{"role": "system", "content": READ_SYS}, {"role": "user", "content": msg}], num_predict=32).strip().split("\n")[0]

def bind(mem, pid, answer, proposed):
    """Map a certified answer string to an identity: proposed dart, another dart of the passage, or a string identity."""
    if hasattr(mem,'resolve_binding') and not mem.legacy:
        return mem.resolve_binding(pid,answer,proposed)
    a = norm(answer)
    if not a:
        return proposed
    if proposed and not proposed.startswith("str:"):
        pn = norm(mem.name(proposed))
        if a == pn or a in pn or pn in a or proposed == a:
            return proposed
    for dt in mem.P[pid]["darts"]:
        es = dt.get("es", [dt["e"]])
        if a in es:
            return dt["e"]
    for dt in mem.P[pid]["darts"]:
        n = norm(mem.name(dt["e"]))
        if n and (n == a or (len(n) > 3 and (n in a or a in n))):
            return dt["e"]
    return "str:" + answer

def backtrack(srch, facts_by_step, snk, trace):
    """Undo the most recent certified non-answer binding and turn it into a counterexample."""
    cand = [j for j in srch.fixed if j not in snk]
    if not cand:
        return False
    j = max(cand)
    e, pid, _ = srch.fixed.pop(j)
    facts_by_step.pop(j, None)
    for k in list(srch.fixed):            # anything certified on top of it goes too
        if k > j and k not in snk:
            srch.fixed.pop(k); facts_by_step.pop(k, None)
    srch.refuted |= {(j, src, pid) for src in srch.sources_of(j, pid)}
    trace.append(("backtrack", j, pid))
    return True

def orbit_answer(question, plan, mem, scorer, cfg, verify_fn, read_fn, cls=FoldedSearch):
    srch = cls(scorer, frontier=cfg["frontier"])
    budget = cfg["verify_budget"]
    trace, facts_by_step = [], {}
    snk = sinks(plan)
    answers = {}
    calls = 0
    rounds = 0
    fails_after = {}
    while calls < budget and rounds < 12:
        rounds += 1
        tables = srch.run(plan)
        # best uncertified sink candidate
        todo = [s for s in snk if s not in answers]
        if not todo:
            break
        s = todo[0]
        fr = srch.frontier(tables[s], 1)
        if not fr:
            trace.append(("no_candidate", s))
            if not cfg.get("backtrack", 0) or not backtrack(srch, facts_by_step, snk, trace):
                break
            continue
        key, (score, _) = fr[0]
        chain = srch.chain(tables, plan, s, key)
        failed = False
        for (j, pid, src, binding) in chain:
            if j in srch.fixed:
                continue
            names = {k: srch.fixed[k][2] for k in srch.fixed}
            subq = fill(plan[j]["q"], names)
            facts = [facts_by_step[k] for k in plan[j]["deps"] if k in facts_by_step]
            ok, ans = verify_fn(subq, mem.P[pid], facts)
            calls += 1
            trace.append({"step": j, "pid": pid, "q": subq, "ok": ok, "ans": ans,
                          "proposed": None if isinstance(binding, tuple) else mem.name(binding)})
            if not ok:
                srch.refuted.add((j, src, pid))
                failed = True
                fails_after[j] = fails_after.get(j, 0) + 1
                if cfg.get("backtrack", 0) and any(d in srch.fixed for d in plan[j]["deps"]) and fails_after[j] >= cfg["backtrack"]:
                    fails_after[j] = 0
                    backtrack(srch, facts_by_step, snk, trace)
                break
            if j in snk:
                answers[j] = ans
                srch.fixed[j] = (binding, pid, ans)
            else:
                b = bind(mem, pid, ans, binding)
                srch.fixed[j] = (b, pid, ans or mem.name(b))
            facts_by_step[j] = f"{subq} -> {srch.fixed[j][2]}"
            if calls >= budget:
                break
        if failed:
            continue
    # context: certified passages first, then the best uncertified chain passages
    certified = [srch.fixed[j][1] for j in sorted(srch.fixed)]
    ctx = list(dict.fromkeys(certified))
    if len(ctx) < cfg["ctx_k"]:
        tables = srch.run(plan)
        for s in snk:
            for key, _ in srch.frontier(tables[s], 3):
                for (_, pid, _, _) in srch.chain(tables, plan, s, key):
                    if pid not in ctx:
                        ctx.append(pid)
    if len(ctx) < cfg["ctx_k"]:
        for p in scorer.dense(scorer.qvec(question), cfg["ctx_k"]):
            if p not in ctx:
                ctx.append(p)
    ctx = ctx[: cfg["ctx_k"]]
    facts = [facts_by_step[k] for k in sorted(facts_by_step)]
    complete = all(s in answers for s in snk)
    pred = read_fn(question, [mem.P[p] for p in ctx], facts)
    return pred, ctx, {"trace": trace, "complete": complete, "verify_calls": calls, "facts": facts}

def orbit_nocert(question, plan, mem, scorer, cfg, read_fn):
    srch = FoldedSearch(scorer, frontier=cfg["frontier"])
    tables = srch.run(plan)
    ctx = []
    for s in sinks(plan):
        for key, _ in srch.frontier(tables[s], 3):
            for (_, pid, _, _) in srch.chain(tables, plan, s, key):
                if pid not in ctx:
                    ctx.append(pid)
    ctx = ctx[: cfg["ctx_k"]]
    return read_fn(question, [mem.P[p] for p in ctx], []), ctx, {}

def dense_rag(question, mem, scorer, cfg, read_fn):
    qv = scorer.qvec(question)
    cos = mem.emb @ qv
    ctx = [int(i) for i in np.argsort(-cos)[: cfg["ctx_k"]]]
    return read_fn(question, [mem.P[p] for p in ctx], []), ctx, {}

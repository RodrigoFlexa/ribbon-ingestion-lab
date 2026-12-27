import re
from .textnorm import norm

REASON_SYSTEM = (
    "You are retrieving evidence for a multi-hop question. Produce exactly one concise "
    "next reasoning sentence grounded in the retrieved passages, identifying the next "
    "relevant fact or unresolved entity. Do not guess unsupported facts. "
    "If the accumulated evidence is sufficient to answer the original question, "
    "output 'The answer is: <short answer>'. Otherwise output one sentence only. "
    "The next retrieval query will be that sentence."
)

REASON_EXAMPLES = (
    ("Question: In which city was the author of the fictional novel The Copper Garden born?\n"
     "Passages:\n[The Copper Garden] The novel was written by Mira Bell.\nReasoning so far: (none)",
     "The Copper Garden was written by Mira Bell."),
    ("Question: In which city was the author of the fictional novel The Copper Garden born?\n"
     "Passages:\n[The Copper Garden] The novel was written by Mira Bell.\n"
     "[Mira Bell] Mira Bell was born in Northport.\nReasoning so far: The Copper Garden was written by Mira Bell.",
     "The answer is: Northport."),
)

def ircot_answer(question, mem, retrieve, chat, reader,
                 k=2, ctx_k=5, max_steps=8):
    """IRCoT-style alternating reason/retrieve, same final direct reader.

    The original paper uses BM25/other LMs and up to 15 retrieved paragraphs;
    this controlled adaptation uses the local Llama and a 5-passage cap.
    No ORBIT planner, identity graph or gold evidence is consulted.
    """
    ids = []
    trace = []
    seen_queries = set()
    sentences = []

    def add(query):
        # Retrieve top-k, deduplicate, keep accumulation order.
        initial = list(retrieve(query, k))
        added = []
        for pid in initial:
            pid = int(pid)
            if pid not in ids and len(ids) < ctx_k:
                ids.append(pid)
                added.append(pid)
        trace.append({"kind": "retrieve", "query": query, "retrieved": initial, "added": added})
        return added

    add(question)
    seen_queries.add(norm(question))
    for step in range(max_steps):
        passages = "\n\n".join(f"[{mem.P[p]['title']}] {mem.P[p]['text']}" for p in ids)
        msgs = [{"role": "system", "content": REASON_SYSTEM}]
        for inp, out in REASON_EXAMPLES:
            msgs.extend([{"role":"user","content":inp},{"role":"assistant","content":out}])
        msgs.append({"role": "user", "content":
            f"Question: {question}\nPassages:\n{passages}\nReasoning so far: " +
            (" ".join(sentences) if sentences else "(none)")})
        sentence = chat(msgs, num_predict=96).strip().split("\n")[0].strip()
        trace.append({"kind":"reason","step":step,"sentence":sentence})
        if not sentence or re.search(r"\b(?:the )?answer is\s*:?", sentence, re.I):
            break
        key = norm(sentence)
        if not key or key in seen_queries or len(ids) >= ctx_k:
            break
        seen_queries.add(key)
        sentences.append(sentence)
        add(sentence)
    return reader(question, [mem.P[p] for p in ids], []), ids, {"trace":trace, "reason_steps":sum(t["kind"]=="reason" for t in trace)}

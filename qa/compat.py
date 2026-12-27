"""Pure helpers extracted from the previous campaign; no Ollama client."""
import re
from . import orbit_core as core
from .textnorm import norm

CFG=dict(frontier=10,verify_budget=8,ctx_k=5,dense_hop=5,backtrack=0)

def locate(passage,answer):
    if not answer or not answer.strip():return None
    for field in ('text','title'):
        t=answer.strip()
        match=re.search((r'(?<!\w)' if re.match(r'\w',t[0]) else '')+re.escape(t)+(r'(?!\w)' if re.match(r'\w',t[-1]) else ''),passage[field],re.I)
        if match:return dict(field=field,start=match.start(),end=match.end(),text=match[0])

def context(mem,scorer,question,pids,k=5):
    ids=list(dict.fromkeys(pids))[:k]
    if len(ids)<k:
        cos=mem.emb@scorer.qvec(question)
        for pid in sorted(range(len(cos)),key=lambda i:(-float(cos[i]),i))[:k]:
            if pid not in ids:ids.append(pid)
            if len(ids)==k:break
    return ids

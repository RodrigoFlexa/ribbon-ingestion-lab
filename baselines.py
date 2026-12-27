"""Frozen legacy adapter and old reference-preserving baselines."""
import tempfile, time
from pathlib import Path
from ingestion import mention
import legacy_builder as mod
from storage import atomic
from data import load

def legacy_build(eps,nlp):
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'corpus.json';raw=Path(tmp)/'memory.json'
        # The frozen builder uses open() without encoding; ASCII-safe JSON.
        import json
        path.write_text(json.dumps([{'title':p['title'],'text':p['text']} for p in eps],ensure_ascii=True),encoding='ascii')
        st=time.monotonic();mod.build(str(path),str(raw));elapsed=time.monotonic()-st
        memory=json.loads(raw.read_text(encoding='utf8'))
    result=[]
    for p,oldp,doc in zip(eps,memory['passages'],nlp.pipe([p['text'] for p in eps],batch_size=32)):
        entmap={e.start+1:e for e in doc.ents};ms=[]
        for j,d in enumerate(oldp['darts']):
            pos=d['pos'];typ=d['type'] if d['type']!='MISC' else 'OTHER'
            if pos==0:a,b=-1,-1
            elif pos<=len(doc):
                t=doc[pos-1];a=t.idx;b=t.idx+len(t.text)
                if d['kind']=='ner' and pos in entmap:b=entmap[pos].end_char
                elif d['kind']=='gaz':
                    for L in range(1,min(9,len(doc)-pos+1)+1):
                        sp=doc[pos-1:pos-1+L]
                        if mod.norm(sp.text)==d['e']:b=sp.end_char
            else:continue
            m=mention(p['id'],p['title'],p['text'],a,b,typ,d['kind']);m['mid']+=f':{j}'
            m['clusters']=list(dict.fromkeys(d.get('es',[d['e']])));m['legacy_entity']=d['e'];ms.append(m)
        result.append({'pid':p['id'],'mentions':ms,'stats':{},'cost':{},'seconds':elapsed/len(eps)})
    return result

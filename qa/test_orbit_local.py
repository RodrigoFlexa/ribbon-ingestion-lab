"""Deterministic tests of local search, soft identity and reflection (no LLM)."""
import json
import gzip
from pathlib import Path
import tempfile
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import orbit_core as core
from .orbit_local import TypedRibbon, LocalEngine, config, reflect, grounded_verdict
from .run_local import plan_for, retrieve, read, metrics, run
from .textnorm import norm


class Fixture:
    def __init__(self, folder):
        specs=[('Copper Garden','Copper Garden was written by Mira Bell.', [('work',1,'WORK'),('mira',6,'PER')]),
               ('Mira Bell (athlete)','Mira Bell was born in Southport. She runs races.', [('mira',1,'PER'),('south',6,'LOC')]),
               ('Mira Bell (writer)','Mira Bell was born in Northport. She writes novels.', [('mira',1,'PER'),('north',6,'LOC')]),
               ('Mira Bell NER error','Mira Bell published a novel.', [('mira',1,'ORG')])]
        names=dict(work='Copper Garden',mira='Mira Bell',south='Southport',north='Northport')
        # The legacy access IDs are normalized names, not definitive identity.
        self.names={k:norm(v) for k,v in names.items()};passages=[];entities={}
        for i,(title,txt,darts) in enumerate(specs):
            ds=[]
            for k,pos,typ in darts:
                e=self.names[k];ds.append(dict(e=e,es=[e],pos=pos,type=typ,kind='ner'))
                entities.setdefault(e,dict(name=names[k],type=typ,passages=[]))['passages'].append(i)
            passages.append(dict(id=i,title=title,text=txt,darts=ds,lower_tokens=['<t>']+core.tokenize(txt)))
        f=Path(folder)/'m.json';f.write_text(json.dumps(dict(passages=passages,entities=entities)),encoding='utf8')
        # Strong first hop, tied near-homonyms with the wrong one slightly higher.
        e=np.array([[1,0,0],[0,1,0],[0,.998,.0632],[0,0,1]],np.float32)
        p=Path(folder)/'e.npy';np.save(p,e)
        self.mem=core.Memory(str(f),str(p),norm);self.index=TypedRibbon(self.mem)
        self.plan=[dict(q='Who wrote Copper Garden?',deps=[],type='PER'),dict(q='Where was #1 born?',deps=[0],type='LOC')]

    def vectors(self,texts,document=False):
        return np.asarray([[1,0,0] if 'wrote' in s.lower() else [0,1,0] for s in texts],np.float32)


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.f=Fixture(self.tmp.name)

    def tearDown(self):self.tmp.cleanup()

    def test_type_is_local_and_soft(self):
        idx=self.f.index;match=idx.anchors[0][1];mismatch=idx.anchors[3][0]
        self.assertGreater(idx.type_weight(match,'PER'),idx.type_weight(mismatch,'PER'))
        self.assertGreater(idx.type_weight(mismatch,'PER'),0)
        self.assertLess(idx.identity_potential(match,mismatch,config()),0)
        self.assertEqual(idx.type_weight(mismatch,'ANY'),1)

    def test_reflection_veto_and_re_search(self):
        f=self.f;engine=LocalEngine(f.index,f.vectors,config(10,5))
        initial=engine.search(f.plan)
        self.assertEqual(initial[0].pids,(0,1))
        def verify(e):
            if e.step==0:return dict(status='supported',answer='Mira Bell',quote='Copper Garden was written by Mira Bell.',reason='ok')
            if e.pid==1:return dict(status='contradicted',reason='different_entity',answer='',quote='She runs races.')
            return dict(status='supported',answer='Northport',quote='Mira Bell was born in Northport.',reason='ok')
        final,info=reflect(engine,f.plan,verify,8)
        self.assertEqual(final[0].pids,(0,2));self.assertTrue(info['fully_certified'])
        self.assertEqual(info['blocked_count'],1)
        self.assertTrue(all(not any(e.key in engine.blocked for e in w.edges) for w in final))
        self.assertEqual({r['pid'] for r in info['certificates']},{0,2})
        self.assertEqual(LocalEngine(f.index,f.vectors,config()).search(f.plan)[0].pids,(0,1)) # immutable memory

    def test_verdict_grounding(self):
        f=self.f;e=LocalEngine(f.index,f.vectors,config()).search(f.plan)[0].edges[0]
        for raw in (dict(status='supported',answer='Mira Bell',quote='fabricated'),
                    dict(status='supported',answer='Copper Garden',quote='Copper Garden was written by Mira Bell.'),
                    dict(status='contradicted',reason='wrong_relation',quote='missing text')):
            self.assertEqual(grounded_verdict(raw,e,f.index)['status'],'indeterminate')

    def test_convergent_plan(self):
        f=self.f
        plan=[f.plan[0],dict(q='Which city is mentioned together with Mira Bell?',deps=[],type='LOC'),
              dict(q='Where was #1 born in #2?',deps=[0,1],type='LOC')]
        ws=LocalEngine(f.index,f.vectors,config()).search(plan)
        self.assertTrue(ws)
        self.assertEqual(len(ws[0].edges),3)
        for w in ws:
            for e in w.edges:
                self.assertEqual(e.inputs,tuple(w.edges[d].output for d in plan[e.step]['deps']))

    def test_shared_reader_and_ablation(self):
        f=self.f
        class API:
            stats=Counter()
            def vectors(self,x,document=False):return f.vectors(x,document)
            def embed(self,x):return self.vectors([x])[0]
            def fits(self,*_):return True
            def chat(self,messages,*_):
                self.stats['reader_calls']+=1
                self.last=messages
                return 'Northport'
        api=API()
        for method in ('rag_dense','orbit_b0','refined_b0'):
            ctx,info=retrieve(method,'Where was the Copper Garden writer born?',f.plan,f.mem,f.index,api,10,3,8)
            self.assertLessEqual(len(ctx),3)
            pred,actual=read(api,'Where was the Copper Garden writer born?',f.mem,ctx)
            self.assertEqual(actual,ctx);self.assertEqual(pred,'Northport')
            self.assertNotIn('gold',api.last[-1]['content'])
        self.assertEqual(api.stats['reader_calls'],3)
        row=metrics(dict(gold_pids=[0,2],answer='Northport'), 'Northport',[0,1,2],[0,1])
        self.assertEqual(row['recall5'],1.);self.assertEqual(row['recall_context'],.5);self.assertFalse(row['complete'])

    def test_invalid_plan_falls_back(self):
        class API:
            def obj(self,*_):return {'steps':[{'q':'Who is #3?','deps':[3],'type':'PER'}]}
        plan,errors=plan_for(API(),'Who wrote Copper Garden?')
        self.assertTrue(errors);self.assertEqual(plan[0]['deps'],[])

    def test_runner_journals_and_resume(self):
        f=self.f;root=Path(self.tmp.name)/'orbit';(root/'data').mkdir(parents=True);(root/'mem').mkdir()
        raw=json.loads((Path(self.tmp.name)/'m.json').read_text(encoding='utf8'))
        eps=[{k:p[k] for k in ('id','title','text')} for p in raw['passages']]
        (root/'data/musique_corpus.json').write_text(json.dumps(eps),encoding='utf8')
        q={'id':'q1','question':'Where was the Copper Garden writer born?','answer':'Northport','gold_pids':[0,2]}
        (root/'data/musique_q.json').write_text(json.dumps([q]),encoding='utf8')
        with gzip.open(root/'mem/musique_memory.json.gz','wt',encoding='utf8') as stream:json.dump(raw,stream)
        np.save(root/'mem/musique_emb_ollama_nomic-embed-text.npy',f.mem.emb)
        class MockOllama:
            def __init__(self,*_):
                self.stats=Counter();self.cache={};self.chat_info={'digest':'mockchat'};self.embed_info={'digest':'mockembed'}
            def vectors(self,x,document=False):return f.vectors(x,document)
            def embed(self,x):return self.vectors([x])[0]
            def fits(self,*_):return True
            def obj(self,messages,num_predict,stage):
                self.stats.update(llm_calls=1,prompt_tokens=10,output_tokens=5)
                if stage=='plan':return {'steps':[dict(s,deps=[d+1 for d in s['deps']]) for s in f.plan]}
                content=messages[-1]['content']
                if 'Who wrote' in content:return dict(status='supported',supported=True,answer='Mira Bell',quote='Copper Garden was written by Mira Bell.')
                if 'Southport' in content:return dict(status='contradicted',reason='different_entity',quote='She runs races.')
                return dict(status='supported',supported=True,answer='Northport',quote='Mira Bell was born in Northport.')
            def chat(self,*_):
                self.stats.update(llm_calls=1,prompt_tokens=10,output_tokens=5)
                return 'Northport'
        out=Path(self.tmp.name)/'run';a=SimpleNamespace(orbit_root=root,out=out,url='mock',model='llama3.1:8b',context=8192,
              n=None,seed=172,methods=['rag_dense','orbit_b0','refined_b0','refined','orbit_original'],beam=10,context_k=3,verify_budget=8)
        with patch('qa.run_local.Ollama',MockOllama):
            run(a);run(a)
        for m in a.methods:
            rows=(out/f'{m}.jsonl').read_text(encoding='utf8').splitlines()
            self.assertEqual(len(rows),1);self.assertEqual(json.loads(rows[0])['id'],'q1')
        self.assertEqual(len((out/'plans.jsonl').read_text().splitlines()),1)
        self.assertEqual(json.loads((out/'paired.json').read_text())['refined - refined_b0']['n'],1)


if __name__=='__main__':unittest.main()

"""Mock complete multi-dataset campaign and resume without real LLM calls."""
from collections import Counter
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .campaign_local import run, DATASETS, ordered_questions
from .test_orbit_local import Fixture


class Tests(unittest.TestCase):
    def test_full_campaign_and_resume_with_missing_embeddings(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Fixture(tmp);root=Path(tmp)/'orbit';(root/'data').mkdir(parents=True);(root/'mem').mkdir()
            raw=json.loads((Path(tmp)/'m.json').read_text(encoding='utf8'))
            eps=[{k:p[k] for k in ('id','title','text')} for p in raw['passages']]
            for ds in DATASETS:
                (root/'data'/f'{ds}_corpus.json').write_text(json.dumps(eps),encoding='utf8')
                qs=[dict(id=f'q{i}',question='Where was the Copper Garden writer born?',answer='Northport',gold_pids=[0,2],shape='2hop') for i in range(2)]
                (root/'data'/f'{ds}_q.json').write_text(json.dumps(qs),encoding='utf8')
                with gzip.open(root/'mem'/f'{ds}_memory.json.gz','wt',encoding='utf8') as stream:json.dump(raw,stream)
                if ds!='hotpotqa':np.save(root/'mem'/f'{ds}_emb_ollama_nomic-embed-text.npy',f.mem.emb)
            class MockAPI:
                def __init__(self,*_):self.stats=Counter();self.cache={};self.chat_info={'digest':'mock-chat'};self.embed_info={'digest':'mock-embed'};self.dim=None
                def fits(self,*_):return True
                def vectors(self,texts,document=False):return f.vectors(texts,document)
                def embed(self,t):return self.vectors([t])[0]
                def obj(self,messages,num_predict,stage):
                    self.stats.update(llm_calls=1,prompt_tokens=10,output_tokens=5)
                    if stage=='plan':return {'steps':[dict(s,types=[s['type']],deps=[d+1 for d in s['deps']]) for s in f.plan]}
                    if stage=='reader':return {'answer':'Northport','intermediate':[]}
                    return {'supported':False,'answer':'','quote':''}
            out=Path(tmp)/'runs';out.mkdir();a=SimpleNamespace(url='mock',model='llama3.1:8b',context=8192,
                orbit_root=root,out=out,datasets=list(DATASETS),methods=['orbit_original','folded_multi','folded_multi_cert','rag_dense'],
                seed=2027,block=1,context_k=3,verify_budget=2,beam=6)
            with patch('qa.campaign_local.RetryOllama',MockAPI):run(a);run(a)
            progress=json.loads((out/'progress.json').read_text(encoding='utf8'))
            self.assertEqual(progress['done'],24);self.assertTrue(progress['completed'])
            self.assertTrue((out/'assets'/'hotpotqa'/'complete.json').is_file())
            for ds in DATASETS:
                for m in a.methods:
                    self.assertEqual(len((out/ds/f'{m}.jsonl').read_text(encoding='utf8').splitlines()),2)
                paired=json.loads((out/ds/'paired.json').read_text(encoding='utf8'))
                self.assertEqual(paired['folded_multi - orbit_original']['n'],2)

    def test_full_order(self):
        rows=[{'id':str(i)} for i in range(100)]
        a=ordered_questions(rows,42,'musique');b=ordered_questions(rows,42,'musique')
        self.assertEqual(a,b);self.assertEqual(len(a),100);self.assertEqual({q['id'] for q in a},{q['id'] for q in rows})


if __name__=='__main__':unittest.main()

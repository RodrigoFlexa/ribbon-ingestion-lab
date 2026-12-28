"""No remote service or downloaded models: test server integration and resume."""
from collections import Counter
from contextlib import contextmanager
import gzip
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import campaign_server_v4 as server
from . import campaign_local as base
from .test_orbit_local import Fixture


class Tests(unittest.TestCase):
    def test_server_threads_and_pause_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);f=Fixture(folder);root=folder/'orbit'
            (root/'data').mkdir(parents=True);(root/'mem').mkdir()
            raw=json.loads((folder/'m.json').read_text(encoding='utf8'))
            eps=[{k:p[k] for k in ('id','title','text')} for p in raw['passages']]
            for ds in base.DATASETS:
                qs=[dict(id=f'{ds}-{i}',question='Where was the Copper Garden writer born?',answer='Northport',gold_pids=[0,2]) for i in range(3)]
                (root/'data'/f'{ds}_corpus.json').write_text(json.dumps(eps),encoding='utf8')
                (root/'data'/f'{ds}_q.json').write_text(json.dumps(qs),encoding='utf8')
                with gzip.open(root/'mem'/f'{ds}_memory.json.gz','wt',encoding='utf8') as stream:json.dump(raw,stream)
            class LocalStats:
                def __init__(self):self.local=threading.local()
                @property
                def stats(self):
                    if not hasattr(self.local,'stats'):self.local.stats=Counter()
                    return self.local.stats
            seen_threads=set()
            class MockClient(LocalStats):
                model='qwen2.5:14b';mode='json_schema';model_info={'id':model,'root':'mock','max_model_len':8192,'created':1}
                def fits(self,messages,schema,output):return True
                @contextmanager
                def stage(self,name):yield
                def chat(self,messages,fmt,num_predict):
                    seen_threads.add(threading.get_ident());time.sleep(.002)
                    self.stats.update(llm_calls=1,prompt_tokens=10,output_tokens=3)
                    if fmt is server.NATIVE:
                        return json.dumps({'steps':[dict(q=s['q'],type=s['type'],deps=[d+1 for d in s['deps']]) for s in f.plan]})
                    if fmt is server.MULTI:
                        return json.dumps({'steps':[dict(q=s['q'],types=[s['type']]) for s in f.plan]})
                    if fmt is server.VERIFY:return json.dumps({'supported':False,'answer':''})
                    if fmt is server.READ:return json.dumps({'facts':['[0] writer','[2] birthplace'],'answer':'Northport'})
                    raise AssertionError('Unexpected schema')
                def close(self):pass
            class MockEncoder(LocalStats):
                tag='e5-mock';meta={'model':'mock'};dim=3
                def __init__(self,*_):super().__init__()
                def vectors(self,texts,document=False):
                    self.stats['embedding_texts']+=len(texts)
                    if document:return f.mem.emb[:len(texts)]
                    return f.vectors(texts)
                def embed(self,q):return self.vectors([q])[0]
                def close(self):pass
            class MockRanker:
                def __init__(self,*_):pass
                def score(self,pairs):return [.9 if 'writer' in doc.lower() or 'written by' in doc.lower() else .1 for _,doc in pairs]
            snap=folder/'revision';snap.mkdir();(snap/'config.json').write_text('{}')
            out=folder/'out';out.mkdir();a=SimpleNamespace(out=out,orbit_root=root,asset_dir=folder/'assets',datasets=list(base.DATASETS),
                methods=list(server.METHODS),seed=2028,allow_other_cohort=True,embed_model='mock',embed_device='cpu',embed_revision=None,
                offline_encoder=True,embed_batch=8,reranker_model='mock',reranker_revision='revision',reranker_device='cpu',offline_reranker=True,
                doctor=False,observed_config=None,context=8192,context_k=3,verify_budget=2,beam=8,revision='mock',tokenizer='mock',workers=2,block=2,stop_after=1)
            with patch('qa.campaign_server_v4.configure_api',side_effect=lambda *_:MockClient()),patch('qa.campaign_server_v4.Encoder',MockEncoder),patch('qa.campaign_server_v4.LockedRanker',MockRanker),patch('qa.campaign_server_v4.reranker_snapshot',return_value=snap):
                server.run(a)
                p=base.read_json(out/'progress.json');self.assertEqual(p['done'],18);self.assertEqual(p['phase'],'paused')
                a.stop_after=None;server.run(a);server.run(a)
            p=base.read_json(out/'progress.json');self.assertEqual(p['done'],54);self.assertTrue(p['completed']);self.assertGreaterEqual(len(seen_threads),2)
            for ds in base.DATASETS:
                for m in server.METHODS:
                    rows=base.journal(out/ds/f'{m}.jsonl');self.assertEqual(len(rows),3);self.assertEqual(len({r['id'] for r in rows}),3)
                    self.assertTrue(all(r['f1']==1. and r['cost']['llm_calls']>=1 for r in rows))
                self.assertEqual(len(base.journal(out/ds/'plans_native.jsonl')),3)
                self.assertEqual(len(base.journal(out/ds/'plans_v3.jsonl')),3)
                paired=base.read_json(out/ds/'paired.json');self.assertEqual(paired['orbit_neural - hybrid_neural']['n'],3)
                self.assertIn('f1_delta_ci95_percentile',paired['orbit_neural - orbit_b0'])
                self.assertNotIn('outside_local_development_and_pilot',base.read_json(out/ds/'summary.json')['orbit_neural'])

    def test_schema_select_is_explicit(self):
        for system,schema in ((server.legacy.PLAN_SYS,server.NATIVE),(server.planner.SYSTEM,server.MULTI),(server.legacy.VERIFY_SYS,server.VERIFY),(server.v4.READ_SYSTEM,server.READ)):
            self.assertIs(server.schema_for([{'role':'system','content':system}]),schema)
        with self.assertRaises(ValueError):server.schema_for([{'role':'system','content':'unknown prompt'}])


if __name__=='__main__':unittest.main()

"""V2 regression tests: semantic units, multi-types, DAG repair and evidence."""
from dataclasses import replace
import tempfile
import unittest

from .test_orbit_local import Fixture
from .orbit_local_v2 import (Engine,MultiRibbon,make_plan,parse_plan,important_names,
                            semantic_key,reflect,v2_config,check_verdict)
from .run_local_v2 import MultiScorer
from .ablate_local_types import Scorer as AblationScorer


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.f=Fixture(self.tmp.name);self.idx=MultiRibbon(self.f.mem)
    def tearDown(self):self.tmp.cleanup()

    def test_types_many_not_just_one(self):
        a=self.idx.anchors[0][1]
        single=self.idx.multi_weight(a,['ORG'],'multi')
        multiple=self.idx.multi_weight(a,['ORG','PER','LOC'],'multi')
        self.assertGreater(multiple,single)
        self.assertEqual(self.idx.multi_weight(a,['ANY'],'multi'),1.)
        self.assertEqual(self.idx.multi_weight(a,['ORG'],'none'),1.)

    def test_planner_recovers_deps_from_refs(self):
        raw={'steps':[{'q':'Who wrote Copper Garden?','types':['PERSON']},
             {'q':'Where was #1 born?','types':['LOCATION','ORGANIZATION'],'deps':[9]}]}
        plan,errors=parse_plan(raw,'Q');self.assertFalse(errors)
        self.assertEqual(plan[1]['deps'],[0]);self.assertEqual(plan[1]['types'],['LOC','ORG'])
        self.assertTrue(parse_plan({'steps':[{'q':'Who is #1?','types':['PER']}]},'Q')[1])

    def test_anchor_repair_and_raw_audit(self):
        class API:
            n=0
            def fits(self,*_):return True
            def obj(self,*_):
                self.n+=1
                if self.n==1:return {'steps':[{'q':'Who wrote the novel?','types':['PER']}]}
                return {'steps':[{'q':'Who wrote Copper Garden?','types':['PER']}]}
        api=API();plan,audit=make_plan(api,'Who wrote Copper Garden?',self.f.mem)
        self.assertEqual(api.n,2);self.assertEqual(len(audit['raw_attempts']),2)
        self.assertIn('Copper Garden',plan[0]['q'])

    def test_semantic_key_ignores_duplicate_positions(self):
        f=self.f;engine=Engine(self.idx,f.vectors,v2_config());e=engine.search(f.plan)[0].edges[0]
        altered=replace(e,output=replace(e.output,pos=e.output.pos+2))
        self.assertNotEqual(e.key,altered.key);self.assertEqual(semantic_key(e),semantic_key(altered))

    def test_reflection_distinct_and_grounding(self):
        f=self.f;engine=Engine(self.idx,f.vectors,v2_config());called=[]
        def verify(e):
            k=semantic_key(e);self.assertNotIn(k,called);called.append(k)
            if e.step==0:return dict(status='supported',answer='Mira Bell',quote='Copper Garden was written by Mira Bell.')
            if e.pid==1:return dict(status='contradicted',reason='different_entity',quote='She runs races.')
            if e.pid==2:return dict(status='supported',answer='Northport',quote='Mira Bell was born in Northport.')
            return dict(status='unsupported',reason='absent')
        ws,info=reflect(engine,f.plan,verify,6)
        self.assertTrue(ws);self.assertEqual(len(called),len(info['trace']))
        self.assertTrue(all(not any(semantic_key(e) in engine.denied for e in w.edges) for w in ws))
        self.assertNotEqual(check_verdict({'status':'supported','answer':'Mira Bell','quote':'invented'},ws[0].edges[0],self.idx)['status'],'supported')

    def test_lexical_rescue_and_folded_multitype(self):
        idx=self.idx;f=self.f
        self.assertIn(0,idx.lexical('Copper Garden'))
        sc=MultiScorer(f.mem,lambda q:f.vectors([q])[0],idx)
        a=sc.candidates(0,'PER|LOC',set());self.assertGreater(a[f.names['mira']][1],.2)
        self.assertEqual(len(sc.first_pool(sc.qvec('Who wrote Copper Garden?'),[])),4)

    def test_matched_type_ablation(self):
        idx=self.idx;f=self.f;weights={}
        for mode in ('none','single','multi'):
            sc=AblationScorer(f.mem,lambda q:f.vectors([q])[0],idx,mode)
            weights[mode]=sc.candidates(0,'ORG|PER',set())[f.names['mira']][1]
        self.assertEqual(weights['none'],1.)
        self.assertGreater(weights['multi'],weights['single'])


if __name__=='__main__':unittest.main()

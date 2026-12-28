"""Tests for connected plan and shared extractive-compositional reader."""
import tempfile
import unittest

from .test_orbit_local import Fixture
from .plan_local_v3 import audit, make_plan, read, comparison


class Tests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.f=Fixture(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()

    def test_disconnected_and_reversed_plan_repaired(self):
        class API:
            n=0
            def fits(self,*_):return True
            def obj(self,*_):
                self.n+=1
                if self.n==1:return {'steps':[{'q':'Who wrote Copper Garden?','types':['PER']},
                    {'q':'Which city was recently founded?','types':['LOC']},{'q':'Which book did #2 write?','types':['WORK']}]}
                return {'steps':[{'q':'Who wrote Copper Garden?','types':['PER']},
                    {'q':'Who was the mentor of #1?','types':['PER']}]}
        api=API();p,info=make_plan(api,'Who was the mentor of the author of Copper Garden?',self.f.mem)
        self.assertEqual(api.n,2);self.assertEqual(len(p),2);self.assertFalse(info['remaining_errors'])

    def test_comparison_allows_multiple_sinks(self):
        q='Which film was released first, Copper Garden or Silver Rain?'
        self.assertTrue(comparison(q))
        p=[dict(q='When was Copper Garden released?',types=['DATE'],deps=[]),dict(q='When was Silver Rain released?',types=['DATE'],deps=[])]
        self.assertFalse(audit(p,q,['Copper Garden','Silver Rain']))

    def test_reader_preserves_answer_span(self):
        class API:
            def fits(self,*_):return True
            def obj(self,msgs,*_):
                self.last=msgs
                return dict(intermediate=['Mira Bell wrote Copper Garden'],answer='Northport')
        api=API();ans,ids,raw=read(api,'Where was the author of Copper Garden born?',self.f.mem,[0,2],self.f.plan)
        self.assertEqual(ans,'Northport');self.assertEqual(ids,[0,2]);self.assertIn('Original question:',api.last[-1]['content'])
        self.assertIn('Who wrote Copper Garden?',api.last[-1]['content'])


if __name__=='__main__':unittest.main()

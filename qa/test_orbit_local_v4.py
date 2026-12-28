import tempfile
import unittest
from types import SimpleNamespace

from .test_orbit_local import Fixture
from .orbit_local_v2 import MultiRibbon
from .orbit_local_v4 import BM25, select_evidence, read


class NeuralFixtureRanker:
    def score(self, pairs):
        return [.99 if 'writer' in text.lower() or 'written by' in text.lower() else .05 for _,text in pairs]


class Tests(unittest.TestCase):
    def test_witness_and_hybrid_have_bounded_unique_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder);index=MultiRibbon(f.mem);bm=BM25(f.mem)
            api=SimpleNamespace(embed=lambda q:f.vectors([q])[0])
            for graph in (True,False):
                args=('Where was the Copper Garden writer born?',f.plan,f.mem,index,bm,api,NeuralFixtureRanker(),3,graph)
                ids,info=select_evidence(*args)
                self.assertEqual(len(ids),3);self.assertEqual(len(set(ids)),3)
                self.assertTrue(all(0<=p<len(f.mem.P) for p in ids))
                self.assertEqual(select_evidence(*args)[0],ids)
                self.assertGreater(info['neural_pairs'],0)
                if graph:self.assertTrue(info['witnesses']);self.assertIn(0,ids)
                else:self.assertFalse(info['witnesses'])

    def test_reader_preserves_evidence_and_suppresses_optional_hints_first(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Fixture(folder)
            class API:
                def fits(self,msgs,n):return 'Where was #1 born?' not in msgs[-1]['content']
                def obj(self,msgs,n,stage):return {'facts':['[0] author','[2] birthplace'],'answer':'Northport'}
            answer,ids,_=read(API(),'Where was the writer born?',f.mem,[0,2],f.plan)
            self.assertEqual(answer,'Northport');self.assertEqual(ids,[0,2])


if __name__=='__main__':unittest.main()

import unittest
from .test_nomen import TestNomen, MockEmbed, MockCE
from .nomen import State, compile_question
from .nomen_full import FullSearch, TYPES


class TestFullNomen(unittest.TestCase):
    def fixture(self):
        return FullSearch(TestNomen().fixture(), MockEmbed(), MockCE(), pool=3,
                          beam=3, refs=3, span_cap=6)

    def test_additive_pool_contains_global_and_cards(self):
        s=self.fixture();s.start()
        found={p for p,_ in s.rank_full('Film Azur',['Joana Leal'])}
        self.assertTrue(set(s.dense('Film Azur',3))<=found)
        self.assertTrue(s.cards(['Joana Leal'])<=found)
        self.assertTrue({'PERSON','ORG'}<=TYPES['founder'])

    def test_bridge_uses_literal_occurrence_and_new_passage(self):
        s=self.fixture();s.start()
        options=s.bridge('Film Azur',[(0,0.)],['Film Azur'])
        self.assertTrue(options)
        for _,p,r,o in options:
            self.assertNotEqual(p,r)
            self.assertEqual(s.mem.text[p][o.start:o.end],o.surface)

    def test_full_outputs_witnesses_in_budget(self):
        s=self.fixture()
        q='In which country is the university where the director of Film Azur studied?'
        for m in ('nomen_full','nomen_full_no_lookahead','nomen_full_no_bridge'):
            ids,info=s.retrieve(q,m,3)
            self.assertLessEqual(len(ids),3);self.assertEqual(len(ids),len(set(ids)))
            self.assertEqual(info['status'],'RESOLVED')
            for b in info['witnesses']:
                self.assertIn(b['pid'],ids)
                self.assertEqual(s.mem.text[b['pid']][b['start']:b['end']],b['surface'])


if __name__=='__main__':unittest.main()

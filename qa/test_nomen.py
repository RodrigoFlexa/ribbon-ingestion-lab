import unittest
import numpy as np
from .nomen import compile_question, render, compile_template, Slot, Ref, Memory, Search

class MockEmbed:
    def embed(self,q):
        low=q.lower()
        if 'northern university' in low:return np.array([0.,0.,1.])
        if 'joana leal' in low:return np.array([0.,1.,0.])
        return np.array([1.,0.,0.])

class MockCE:
    def score(self,pairs):
        out=[]
        for q,p in pairs:
            q=q.lower();p=p.lower()
            if 'northern university' in q: good='canada' in p
            elif 'joana leal' in q:good='attended' in p
            else:good='directed' in p
            out.append(8. if good else -5.)
        return out

class MockPointer:
    def spans(self,q,texts):
        w='Northern University' if 'Joana Leal' in q else 'Joana Leal'
        return [[(t.index(w),t.index(w)+len(w),-.05)] if w in t else [] for t in texts]

class TestNomen(unittest.TestCase):
    def test_compile_nested(self):
        q='In which country is the university where the director of Film Azur studied?'
        p=compile_question(q,{'film azur':{'film azur'}})
        self.assertEqual(len(p.slots),2);self.assertEqual(p.slots[1].deps,(0,))
        self.assertEqual(render(p.slots[1].template,{0:'Joana Leal'},p.slots),'the university where Joana Leal studied')
        self.assertEqual(render(p.terminal[0],{0:'Joana Leal',1:'Northern University'},p.slots),'In which country is Northern University?')
        self.assertEqual(render(p.terminal[0],{0:'Joana Leal',1:'Northern University'},p.slots,'none'),q)
        with self.assertRaises(ValueError):render(p.terminal[0],{},p.slots)

    def test_repeated_slot_refused(self):
        s=Slot(0,'the director of Film A',('the director of Film A',),'director',())
        with self.assertRaises(ValueError):compile_template(s.raw+' and '+s.raw,[s],{})

    def fixture(self):
        eps=[{'id':0,'title':'Film Azur','text':'Film Azur was directed by Joana Leal.'},
             {'id':1,'title':'Joana Leal','text':'Joana Leal attended Northern University.'},
             {'id':2,'title':'Northern University','text':'Northern University is located in Canada.'}]
        entities={'film azur':{'name':'Film Azur','passages':[0]},'joana leal':{'name':'Joana Leal','passages':[0,1]},
                  'northern university':{'name':'Northern University','passages':[1,2]},'canada':{'name':'Canada','passages':[2]}}
        raw={'entities':entities,'passages':[dict(p,darts=[]) for p in eps]}
        return Memory(raw,eps,np.eye(3,dtype=np.float32))

    def test_literal_witness_chain_and_final(self):
        q='In which country is the university where the director of Film Azur studied?'
        for m in ('nomen_flat','nomen_ribbon'):
            s=Search(self.fixture(),MockEmbed(),MockCE(),pool=3,beam=3,refs=3,pointer=MockPointer())
            ids,inf=s.retrieve(q,m,3)
            self.assertEqual(set(ids),{0,1,2});self.assertEqual(inf['status'],'RESOLVED')
            for b in inf['witnesses']:
                self.assertIn(b['pid'],ids);self.assertEqual(s.mem.text[b['pid']][b['start']:b['end']],b['surface'])

    def test_no_slots_same_static(self):
        s=Search(self.fixture(),MockEmbed(),MockCE(),pool=3)
        q='Where is Northern University?'
        self.assertEqual(s.retrieve(q,'rag_ce',3)[0],s.retrieve(q,'nomen_flat',3)[0])
        self.assertEqual(s.retrieve(q,'rag_ce',3)[0],s.retrieve(q,'nomen_ribbon',3)[0])

    def test_disk_and_context_literal(self):
        mem=self.fixture();self.assertEqual(mem.disk_pool(['Joana Leal']),{0,1})
        for o in mem.occurrences(0):self.assertEqual(mem.text[0][o.start:o.end],o.surface)

if __name__=='__main__':unittest.main()

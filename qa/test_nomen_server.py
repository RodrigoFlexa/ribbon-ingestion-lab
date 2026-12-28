import json
import unittest
from . import test_nomen as fixtures
from .nomen import compile_question, render
from .nomen_assist import parse, accept, spec, messages, ASSISTED
from .nomen_full import FullSearch
from .campaign_nomen_server import run_one, audit_row, parse_reader, Qwen, READ_PROMPT

Q='In which country is the university where the director of Film Azur studied?'
SPEC={'slots':[{'id':0,'description':'the director of Film Azur','head':'director'},
               {'id':1,'description':'the university where [R0] studied','head':'university'}],
      'terminals':['In which country is [R1]?']}


class FakeQwen:
    def __init__(self,compiler_output=None):self.calls=0;self.events=[];self.compiler_output=compiler_output
    def completion(self,msgs,max_tokens):
        self.calls+=1;self.events.append(('complete',msgs))
        inp=msgs[-1]['content']
        raw=(self.compiler_output or json.dumps(SPEC)) if inp.startswith('{') else 'The answer is: Canada.'
        return raw,dict(raw=raw,prompt_tokens=100,output_tokens=20,finish_reason='stop',calls=1)
    def answer(self,q,passages):
        self.calls+=1;self.events.append(('reader',q,[p['id'] for p in passages]))
        return 'Canada',dict(raw='Facts: [2] Located in Canada.\nAnswer: Canada',parsed=True,facts_before_answer=True,unknown_answer=False,prompt_tokens=100,output_tokens=10,calls=1)


class TestServer(unittest.TestCase):
    def fixture(self,pointer=True):
        return FullSearch(fixtures.TestNomen().fixture(),fixtures.MockEmbed(),fixtures.MockCE(),beam=3,refs=3,span_cap=6,pointer=fixtures.MockPointer() if pointer else None)

    def test_valid_compile_and_reduction(self):
        pg=parse(json.dumps(SPEC),Q,['Film Azur'])
        self.assertEqual(pg.slots[1].deps,(0,));self.assertEqual(spec(pg),SPEC)
        self.assertEqual(render(pg.terminal[0],{0:'Joana Leal',1:'Northern University'},pg.slots),'In which country is Northern University?')
        self.assertEqual(render(pg.terminal[0],{0:'Joana Leal',1:'Northern University'},pg.slots,'none'),Q)

    def test_invalid_compiler_fails_closed(self):
        draft=compile_question(Q,{'film azur'})
        for bad in ('not json','{"slots":[],"slots":[],"terminals":[]}',json.dumps({**SPEC,'terminals':['In which country is [R5]?']}),
                    json.dumps({**SPEC,'terminals':['In which country is Canada?']}),
                    json.dumps({**SPEC,'terminals':['In which country is [R0]?']}),
                    json.dumps({**SPEC,'slots':[dict(id=0,description='the director of [R1]',head='director'),SPEC['slots'][1]]}),
                    json.dumps({**SPEC,'slots':[dict(id=0,description='the director',head='director'),SPEC['slots'][1]]})):
            pg,a=accept(bad,Q,draft,['Film Azur']);self.assertEqual(pg,draft);self.assertFalse(a['accepted'],bad)
        pg,a=accept(json.dumps(SPEC),Q,draft,['Film Azur'],'length');self.assertFalse(a['accepted'])

    def test_comparison_parallel_slots(self):
        q='Which film has the director who was born first, Film Azur or Film Ruby?'
        pg=compile_question(q,{})
        self.assertEqual([s.raw for s in pg.slots],['the director of Film Azur','the director of Film Ruby'])
        self.assertEqual([render(t,{0:'Joana Leal',1:'A. Bell'},pg.slots) for t in pg.terminal],['When was Joana Leal born?','When was A. Bell born?'])
        self.assertEqual(parse(json.dumps(spec(pg)),q,['Film Azur','Film Ruby']).terminal,pg.terminal)

    def test_one_final_call_and_zero_retrieval_calls(self):
        for method in ('rag_dense','rag_hybrid_full','nomen_flat','ribbon_full_static','nomen_full','nomen_full_no_reduce','nomen_full_no_ribbon','nomen_full_no_lookahead','nomen_full_no_bridge','nomen_full_no_pointer'):
            s=self.fixture();client=FakeQwen();r=run_one(s,client,Q,method,3)
            audit_row(r,method,True);self.assertEqual(client.calls,1);self.assertEqual(client.events[0][0],'reader');self.assertEqual(client.events[0][1],Q)
            self.assertEqual(r['retrieval_llm_calls'],0)
            if method=='nomen_full':self.assertGreater(r['info']['cost']['pointer_passages'],0)
            if method=='nomen_full_no_pointer':self.assertNotIn('pointer_passages',r['info']['cost'])
            if method=='nomen_full_no_ribbon':self.assertFalse(r['info']['ribbon'])
            if method=='nomen_full_no_reduce':self.assertEqual(r['info']['rendering'],'none')

    def test_assisted_is_question_only_and_resumable(self):
        for m in ASSISTED:
            s=self.fixture();client=FakeQwen();saved=[]
            r=run_one(s,client,Q,m,3,save_compiler=saved.append);audit_row(r,m,True)
            self.assertEqual(client.calls,2);self.assertTrue(r['compiler_audit']['accepted'])
            input_obj=json.loads(client.events[0][1][-1]['content']);self.assertEqual(input_obj['question'],Q)
            self.assertEqual(set(input_obj),{'question','syntactic_draft'} if m.endswith('correct') else {'question'})
            self.assertNotIn('Canada',json.dumps(input_obj));self.assertNotIn('Joana Leal',json.dumps(input_obj))
            self.assertEqual(client.events[1][1],Q)
            c2=FakeQwen();rr=run_one(s,c2,Q,m,3,cached=saved[0]);self.assertEqual(c2.calls,1)
            self.assertEqual(rr['logical_llm'],2);self.assertEqual(rr['retrieved'],r['retrieved'])
            bad=FakeQwen('not valid');fallback=run_one(s,bad,Q,m,3);self.assertFalse(fallback['compiler_audit']['accepted']);self.assertEqual(bad.calls,2)

    def test_ircot_is_separate(self):
        for method in ('ircot_dense','ircot_hybrid'):
            c=FakeQwen();r=run_one(self.fixture(),c,Q,method,3)
            audit_row(r,method,True);self.assertGreater(r['retrieval_llm_calls'],0);self.assertEqual(r['initial_llm_calls'],0);self.assertEqual(r['reader_calls'],1)

    def test_reader_prompt_and_parser(self):
        self.assertNotIn('suggested plan',READ_PROMPT.lower());self.assertIn('never answer unknown',READ_PROMPT)
        q=Qwen.__new__(Qwen);q.output=256;sent=[]
        def completion(msgs,n):
            sent.extend(msgs);return 'Facts: [0] Fact.\nAnswer: Canada',{'finish_reason':'stop'}
        q.completion=completion
        ans,a=q.answer(Q,[{'id':0,'title':'Test','text':'Evidence text'}]);self.assertEqual(ans,'Canada');self.assertTrue(a['facts_before_answer']);self.assertIn(Q,sent[-1]['content'])
        self.assertEqual(parse_reader('Facts:\n[0] fact.\n**Answer:**\nCanada','stop')[0],'Canada')
        self.assertEqual(parse_reader('Facts: ...\nAnswer: Canada','length')[0],'')
        self.assertFalse(parse_reader('Canada','stop')[1]['parsed'])


if __name__=='__main__':unittest.main()

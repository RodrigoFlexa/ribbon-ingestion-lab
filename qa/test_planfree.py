import unittest
import threading
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np

from .orbit_planfree import analyze, Search
from .campaign_planfree import Reader, parse_answer, run_one, evaluate
from .textnorm import norm


def fixture():
    data=[
        ("The Copper Garden","The Copper Garden was written by Helena.",[("copper garden",1,"WORK"),("helena",7,"PER")]),
        ("Helena","Helena was born in Coimbra.",[("helena",1,"PER"),("coimbra",5,"LOC")]),
        ("Coimbra","Coimbra is a city in Portugal.",[("coimbra",1,"LOC"),("portugal",6,"LOC")]),
        ("Clouds","A cloud is white.",[("clouds",1,"MISC")]),
        ("Portugal","Portugal is a country.",[("portugal",1,"LOC")]),
    ]
    ps=[];entities={};pos=[];disk={}
    for i,(title,text,darts) in enumerate(data):
        ps.append(dict(id=i,title=title,text=text,tok=["<t>"]+text.lower().replace(".","").split(),
                       darts=[dict(e=e,pos=v,type=t) for e,v,t in darts]))
        pos.append({e:[v] for e,v,_ in darts})
        for e,v,t in darts:
            disk.setdefault(e,[]).append(i);entities[e]={"name":e,"types":{t:1}}
    # The third passage deliberately has lower initial dense relevance.
    mem=SimpleNamespace(P=ps,E=entities,pos=pos,disk=disk,emb=np.array([[1,0],[.9,.1],[.4,.8],[-1,0],[.3,.9]],dtype=float))
    encoder=SimpleNamespace(embed=lambda s:np.array([1.,0.]))
    ranker=SimpleNamespace(score=lambda pairs:[float("Clouds" not in p) for q,p in pairs])
    return mem,encoder,ranker


class PlanFreeTest(unittest.TestCase):
    def test_disjoint_tripartition(self):
        mem,_,_=fixture()
        q="In which country was the author of The Copper Garden born?"
        r=analyze(q,mem)
        self.assertEqual(r.entities,("copper garden",))
        self.assertEqual(dict(r.types),{"LOC":1.})
        self.assertIn("author",r.clues);self.assertIn("born",r.clues)
        spans=[(a,b) for a,b,_ in r.entity_spans+r.type_spans+r.clue_spans]
        self.assertTrue(all(b<=c or d<=a for i,(a,b) in enumerate(spans) for c,d in spans[i+1:]))
        multi=analyze("Which organization published The Copper Garden?",mem)
        self.assertEqual(set(dict(multi.types)),{"ORG","MISC"})
        self.assertIn("publish",multi.clues)
        ambiguous=analyze("Who was not born first?",mem)
        self.assertEqual(set(dict(ambiguous.types)),{"PER","ORG"})
        self.assertIn("not",ambiguous.clues);self.assertIn("first",ambiguous.clues)
        mem.E["company"]={"name":"company"}
        late=analyze("The Copper Garden was published by the company in what state?",mem)
        self.assertEqual(dict(late.types),{"LOC":1.})
        self.assertNotIn("company",late.entities);self.assertIn("company",late.clues)
        late_work=analyze("Helena is known for what 1969 satire novel?",mem)
        self.assertIn("WORK",dict(late_work.types))
        self.assertIn("1969",late_work.clues);self.assertIn("satire",late_work.clues)

    def test_paths_are_grounded(self):
        mem,e,r=fixture()
        search=Search(mem,e,r,beam=8,hops=3,pool=1,disk_cap=4,bridge_cap=4)
        ids,info=search.retrieve("In which country was the author of The Copper Garden born?","orbit_planfree",3)
        self.assertGreater(info["expanded"],0)
        self.assertIn(2, {p for w in info["witnesses"] for p in w["pids"]})
        self.assertEqual(len(ids),len(set(ids)))
        for w in info["witnesses"]:
            for edge in w["edges"]:
                ent=edge["entity"]
                self.assertIn(edge["source"],mem.disk[ent]);self.assertIn(edge["dest"],mem.disk[ent])
                self.assertIn(edge["tau_pos"],mem.pos[edge["source"]][ent])
                self.assertIn(edge["sigma_pos"],mem.pos[edge["dest"]][ent])

    def test_no_generation_until_final_and_one_post(self):
        mem,e,r=fixture()
        search=Search(mem,e,r)
        reader=object.__new__(Reader)
        reader.model="qwen2.5:14b";reader.context=8192;reader.output=384
        reader.tokenizer=SimpleNamespace(apply_chat_template=lambda *a,**kw:list(range(20)))
        reader.tokenizer_lock=threading.Lock()
        reader._local=threading.local()
        reader.request=Mock(return_value={"choices":[{"message":{"content":"Facts:\n[2] Coimbra is in Portugal.\nAnswer: Portugal"},"finish_reason":"stop"}],
                                         "usage":{"prompt_tokens":20,"completion_tokens":15}})
        for method in ("rag_dense","hybrid_neural","orbit_planfree"):
            reader.request.reset_mock()
            z=run_one(search,None,"Where was Helena born?",method,3)
            self.assertEqual(z["logical_llm"],0);reader.request.assert_not_called()
            z=run_one(search,reader,"In which country was Helena born?",method,3)
            self.assertEqual(z["logical_llm"],1);self.assertEqual(z["retrieval_llm_calls"],0)
            reader.request.assert_called_once()
            endpoint,body=reader.request.call_args.args
            self.assertEqual(endpoint,"/chat/completions")
            self.assertNotIn("response_format",body)
            self.assertNotIn("suggested plan",str(body).lower())
            self.assertNotIn("reasoning hints",str(body).lower())
            self.assertEqual(z["answer"],"Portugal")
            self.assertTrue(z["reader_audit"]["facts_before_answer"])
            self.assertFalse(z["reader_audit"]["unknown_answer"])
        reader.request.reset_mock()
        reader.request.return_value["choices"][0]["finish_reason"]="length"
        z=run_one(search,reader,"Where was Helena born?","rag_dense",3)
        reader.request.assert_called_once()
        self.assertFalse(z["reader_audit"]["parsed"]);self.assertEqual(z["answer"],"")

    def test_parse_and_metrics(self):
        self.assertEqual(parse_answer("Facts:\n[1] X.\n**Answer:** Portugal"),("Portugal",True))
        self.assertEqual(parse_answer("A paragraph with no marker"),("",False))
        self.assertEqual(evaluate(dict(gold_pids=[0,1],answer="Portugal"),"Portugal",[0,1])["f1"],1.)


if __name__=="__main__":
    unittest.main()

import json, tempfile, unittest
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from ingestion import mention
from evidence import History, query, consolidate
from study import one_arm, METHODS
from data import prepare
from storage import atomic,append,journal
from report import make_report
from oracle import run_oracle
from vllm_client import Client
from anchored_ingestion import annotate

class Fake:
    def __init__(self):self.stats=Counter()
    @contextmanager
    def stage(self,name):
        self.stats[name+'_calls']+=1;yield
    def fits(self,*a):return True
    def chat(self,messages,fmt=None,num_predict=500):
        self.stats.update(llm_calls=1,prompt_tokens=100,output_tokens=20)
        payload=messages[-1]['content']
        keys=fmt['properties']
        if 'groups' in keys:
            inp=json.loads(payload);groups={}
            for x in inp['candidates']:
                if x['hint'] in ('PER','ORG','LOC','WORK','OTHER','EVENT','LANGUAGE','LAW'):
                    groups.setdefault(x['s'].casefold(),{'type':x['hint'],'ids':[]})['ids'].append(x['id'])
            return json.dumps({'groups':list(groups.values()),'refs':[],'reject':[],'add':[]})
        if 'm' in keys:
            # Produce one literal title in the old open extraction format.
            title=payload.splitlines()[0].removeprefix('Title: ')
            return json.dumps({'m':[{'s':title,'o':0,'t':'OTHER','g':'a'}]})
        inp=json.loads(payload)
        if inp and 'g' in inp[0]:
            return json.dumps({'decisions':[{'g':x['g'],'id':'UNCERTAIN'} for x in inp]})
        return json.dumps({'decisions':[{'pair':x['pair'],'verdict':'unknown','left_quote':'','right_quote':''} for x in inp]})

class Tests(unittest.TestCase):
    def test_resume_and_truncated_tail(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'j.jsonl';append(p,{'pid':1})
            with p.open('ab') as f:f.write(b'{"broken"')
            self.assertEqual(journal(p,True),[{'pid':1}]);append(p,{'pid':2})
            self.assertEqual(journal(p),[{'pid':1},{'pid':2}])

    def test_referential_candidates_no_type_filter(self):
        eps=[{'id':i,'title':'A','text':'Mira Finch joined Lab.'} for i in range(2)]
        a=mention(0,'A',eps[0]['text'],0,10,'ORG','ner');b=mention(1,'A',eps[1]['text'],0,10,'PER','ner')
        reg=History(eps);reg.add([a],'disk');self.assertEqual(reg.candidates([b])[0]['id'],'disk')
        b['annotation']='reviewed';consolidate([b],reg,Fake())
        self.assertNotEqual(b['clusters'],['disk']);self.assertEqual(b['soft_candidates'],['disk'])

    def test_unsupported_quote(self):
        class Bad(Fake):
            def chat(self,*a,**k):return '{"decisions":[{"pair":"0","verdict":"same","left_quote":"fabricated","right_quote":"Mira"}]}'
        r=query(Bad(),[{'pair':'0','left_context':'Mira','right_context':'Mira'}])[0]
        self.assertEqual((r['verdict'],r['status']),('unknown','unsupported'))

    def test_referential_reclassification(self):
        p={'id':0,'title':'Language study','text':'Western Catalan is a language. The language is spoken locally.'}
        a=mention(0,p['title'],p['text'],0,15,'ATTR','ner')
        b=mention(0,p['title'],p['text'],30,42,'DESC','description_proposal')
        # Original literal span offsets for "The language".
        start=p['text'].index('The language');b=mention(0,p['title'],p['text'],start,start+len('The language'),'DESC','description_proposal')
        for m in (a,b):m.update(annotation='unreviewed',source_type=m['type'])
        class Annotation(Fake):
            def chat(self,*a,**k):
                return '{"groups":[{"type":"LANGUAGE","ids":["0"]}],"refs":[{"id":"1","to":"0"}],"reject":[],"add":[]}'
        ms,stats=annotate(p,[a,b],Annotation(),referential=True)
        self.assertEqual(ms[0]['role'],'entity');self.assertEqual(ms[0]['type'],'LANGUAGE')
        self.assertEqual(ms[1]['role'],'reference');self.assertEqual(ms[1]['ref'],ms[0]['mid'])

    def test_full_workflow_mock(self):
        inp,labels,_=prepare('.', 'smoke',100,50,71,['challenge']);eps=inp['challenge']
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);atomic(out/'config.json',{'methods':list(METHODS)});atomic(out/'inputs.json',inp);atomic(out/'evaluation_labels.json',labels)
            for m in METHODS:
                one_arm('challenge',m,eps,Fake(),out);one_arm('challenge',m,eps,Fake(),out)
                self.assertEqual(len(journal(out/'challenge'/m/'episodes.jsonl')),len(eps))
            run_oracle('challenge',eps,labels['challenge'],Fake(),out,1)
            self.assertIn('anchored_adaptive',make_report(out));self.assertTrue((out/'challenge'/'oracle'/'summary.json').exists())

    def test_client_cache_context(self):
        class Tok:
            def apply_chat_template(self,messages,**kwargs):return list(range(80))
        calls=[]
        def request(self,endpoint,body=None):
            calls.append(endpoint)
            if endpoint=='/models':return {'data':[{'id':'qwen2.5:14b','root':'test','max_model_len':8192}]}
            return {'choices':[{'message':{'content':'{"ok":true}'},'finish_reason':'stop'}],
                    'usage':{'prompt_tokens':80,'completion_tokens':5}}
        with tempfile.TemporaryDirectory() as d,patch.object(Client,'request',request):
            api=Client(Path(d)/'c.sqlite','http://127.0.0.1:8620/v1','qwen2.5:14b',Tok())
            msg=[{'role':'system','content':'JSON'},{'role':'user','content':'test'}]
            self.assertEqual(api.chat(msg),api.chat(msg));self.assertEqual(api.stats['cache_hits'],1)
            self.assertEqual(api.stats['physical_calls'],1);self.assertFalse(api.fits(msg,None,8192));api.close()

if __name__=='__main__':unittest.main()

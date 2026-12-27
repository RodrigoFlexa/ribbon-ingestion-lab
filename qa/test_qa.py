"""Offline integration/regression tests: no server, model downloads or GPU."""
import json,re,tempfile,unittest
from pathlib import Path
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import numpy as np
import spacy
from data import load
from storage import atomic,journal
from ingestion import mention
from .memory import adapt,Memory,load_arm,validate_rows
from .methods import run_search,SEARCH,BASELINES,make_plan
from .orbit_next import RibbonIndex
from .orbit_planonly import Extractor
from .build_full import annotate_all,link_arm,build_legacy,summarize
from .run import metric_row,execute_arm
from .report import report
from . import build_full as full_module,run as run_module

EPS=[{'id':0,'title':'Copper Garden','text':'Copper Garden was written by Mira Bell.'},
     {'id':1,'title':'Mira Bell','text':'Mira Bell was born in Northport.'},
     {'id':2,'title':'Mira Bell (athlete)','text':'Mira Bell was born in Southport. She runs races.'},
     {'id':3,'title':'Northport','text':'Northport is a town.'}]
Q={'id':'q1','question':'Where was the writer of Copper Garden born?','answer':'Northport','aliases':[],'gold_pids':[0,1]}
PLAN=[{'q':'Who wrote Copper Garden?','deps':[],'type':'PER'},{'q':'Where was #1 born?','deps':[0],'type':'LOC'}]

def rows():
    result=[]
    for p in EPS:
        mentions=[]
        for surface,eid,typ in [('Copper Garden','work','WORK'),('Mira Bell','mira2' if p['id']==2 else 'mira1','PER'),
                                ('Northport','north','LOC'),('Southport','south','LOC')]:
            for match in re.finditer(re.escape(surface),p['text']):
                x=mention(p['id'],p['title'],p['text'],match.start(),match.end(),typ,'ner')
                x.update(clusters=[eid],annotation='reviewed');mentions.append(x)
        result.append({'pid':p['id'],'mentions':mentions})
    return result

class Encoder:
    dim=32
    def __init__(self):self.stats=Counter()
    def vectors(self,texts,document=False):
        vs=[]
        for s in texts:
            a=np.zeros(self.dim,np.float32)
            for w in re.findall(r'\w+',s.lower()):a[int(hashlib.sha1(w.encode()).hexdigest(),16)%self.dim]+=1
            if not a.any():a[0]=1
            vs.append(a/np.linalg.norm(a))
        self.stats['embedding_texts']+=len(vs)
        return np.asarray(vs,dtype=np.float32)
    def embed(self,s):return self.vectors([s])[0]

class API:
    def __init__(self):self.stats=Counter();self.current='other'
    def fits(self,*a):return True
    @contextmanager
    def stage(self,name):
        old=self.current;self.current=name
        try:yield
        finally:self.current=old
    def chat(self,messages,fmt=None,num_predict=500):
        self.stats.update(llm_calls=1,prompt_tokens=10,output_tokens=5,physical_calls=1)
        self.stats[self.current+'_calls']+=1
        if self.current=='plan':
            return json.dumps({'steps':[{'q':x['q'],'deps':[i+1 for i in x['deps']],'type':x['type']} for x in PLAN]})
        if self.current=='reader':return 'Northport'
        if self.current=='reason':return 'The answer is: Northport.'
        if self.current=='verify':
            return json.dumps({'supported':True,'answer':'Mira Bell','status':'indeterminate','quote':''})
        # Local proposal annotation: keep named candidates separate by exact string.
        src=messages[-1]['content']
        props=fmt['properties']
        if 'groups' in props:
            inp=json.loads(src);groups={}
            for item in inp['candidates']:
                if item['hint'] in ('PER','ORG','LOC','WORK','OTHER','EVENT','LANGUAGE','LAW'):
                    groups.setdefault(item['s'].casefold(),{'type':item['hint'],'ids':[]})['ids'].append(item['id'])
            return json.dumps({'groups':list(groups.values()),'refs':[],'reject':[],'add':[]})
        if 'm' in props:
            title=src.splitlines()[0].removeprefix('Title: ')
            return json.dumps({'m':[{'s':title,'o':0,'t':'OTHER','g':'a'}]})
        if 'decisions' in props:
            return json.dumps({'decisions':[{'pair':x['pair'],'verdict':'unknown','left_quote':'','right_quote':''} for x in json.loads(src)]})
        raise AssertionError(self.current)

class MockClient(API):
    model='qwen2.5:14b';model_info={'root':'mock'};mode='json_schema'
    def close(self):pass

class MockEncoder(Encoder):
    meta={'model':'test-encoder','prefixes':['query: ','passage: ']}
    def __init__(self,*args,**kwargs):super().__init__()
    def close(self):pass

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nlp=spacy.load('en_core_web_sm')
    def make_memory(self,mode='hard'):
        encoder=Encoder();raw=adapt(EPS,rows(),self.nlp);emb=encoder.vectors([p['title']+'. '+p['text'] for p in EPS],True)
        return Memory(raw,emb,mode),encoder
    def test_homonyms_not_merged(self):
        m,_=self.make_memory()
        self.assertEqual(m.orbit('mira1',True),{0,1})
        self.assertEqual(m.positions(2,'mira1'),[])
        self.assertEqual(set(m.constants_in('Mira Bell')) , {'mira1','mira2'})
        m,_=self.make_memory('lexical')
        self.assertIn(2,m.orbit('mira1',True))
    def test_incomplete_rejected(self):
        with self.assertRaises(ValueError):validate_rows(EPS,rows()[:-1])
    def test_all_retrieval_methods(self):
        m,e=self.make_memory();api=API();index=RibbonIndex(m)
        self.assertEqual(make_plan(api,Q['question'])[0],PLAN)
        extractor=Extractor(m,e,self.nlp);reuse={}
        for method in (*BASELINES,*SEARCH):
            api.stats.clear();e.stats.clear()
            p=[] if method in BASELINES else PLAN
            answer,ctx,read,info=run_search(method,Q['question'],p,m,index,e,api,beam=4,extractor=extractor,planonly_cache=reuse)
            self.assertTrue(ctx,method);self.assertEqual(len(set(ctx)),len(ctx))
            self.assertTrue(set(read)<=set(ctx))
            if method=='orbit_planonly':self.assertEqual(api.stats['llm_calls'],0)
            else:self.assertEqual(api.stats['reader_calls'],1)
    def test_full_builder_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);api=API()
            build_legacy('musique',EPS,out)
            path=annotate_all('musique','referential',EPS,api,out,1)
            link_arm('musique','anchored_referential',EPS,path,api,out)
            link_arm('musique','anchored_referential',EPS,path,api,out)
            self.assertEqual(len(journal(out/'musique'/'anchored_referential'/'episodes.jsonl')),len(EPS))
            summarize(out,'musique',EPS,['legacy','anchored_referential'])
            emb=Encoder().vectors([p['text'] for p in EPS],True)
            for method in ('legacy','anchored_referential'):
                self.assertEqual(len(load_arm(out,'musique',method,EPS,self.nlp,emb,'hard').P),len(EPS))
    def test_report_pairing(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);m,e=self.make_memory();api=API()
            cfg={'question_ids':{'musique':['q1']},'data':{'musique':{'all_questions':1}},'baselines':list(BASELINES),'memories':['legacy'],'methods':['orbit_b0']}
            atomic(out/'config.json',cfg)
            args=SimpleNamespace(workers=1,context_k=5,beam=4)
            execute_arm('musique','flat',BASELINES,[Q],{},m,None,e,api,out,args)
            p={Q['id']:{'plan':PLAN,'errors':[],'cost':{'llm_calls':1,'prompt_tokens':20}}}
            execute_arm('musique','legacy',['orbit_b0'],[Q],p,m,RibbonIndex(m),e,api,out,args)
            execute_arm('musique','legacy',['orbit_b0'],[Q],p,m,RibbonIndex(m),e,api,out,args)
            self.assertIn('orbit_b0',report(out,True))
            summary=load(out/'summary.json')
            self.assertEqual(summary['musique']['groups']['legacy/orbit_b0']['paired_vs']['flat/rag_dense']['n'],1)

    def test_end_to_end_all_exported_questions(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data=root/'data';data.mkdir()
            atomic(data/'musique_corpus.json',[{'title':p['title'],'text':p['text']} for p in EPS])
            atomic(data/'musique_q.json',[Q,dict(Q,id='q2')])
            common=dict(data_root=root,datasets=['musique'],memories=['legacy','anchored_referential'],workers=1,
                        model='qwen2.5:14b',revision='mock',tokenizer='mock',context=8192)
            b=SimpleNamespace(**common,out=root/'memory',cache_from=[],annotation_workers=1)
            with patch.object(full_module,'configure_api',return_value=MockClient()):full_module.build(b)
            a=SimpleNamespace(**common,out=root/'qa',memory_root=root/'memory',n=None,methods=['orbit_b0','orbit_planonly','orbit_planreader'],
                              identity_mode='hard',context_k=5,beam=4,embedding_cache=None,embed_model='mock',embed_device='cpu',
                              embed_revision=None,offline_encoder=True,embed_batch=2)
            with patch.object(run_module,'configure_api',return_value=MockClient()),patch.object(run_module,'Encoder',MockEncoder):
                run_module.run(a)
            cfg=load(a.out/'config.json')
            self.assertEqual(cfg['question_ids']['musique'],['q1','q2'])
            summary=load(a.out/'summary.json')['musique']['groups']
            self.assertEqual(len(summary),8)
            self.assertTrue(all(g['complete'] and g['done']==2 for g in summary.values()))

if __name__=='__main__':unittest.main()

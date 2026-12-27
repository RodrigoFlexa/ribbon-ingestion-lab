"""Evaluation-only labels and probes. Never imported by the ingestion engine."""
from __future__ import annotations
from collections import Counter, defaultdict
import re
from ingestion import norm, base, name_score


def challenge():
    """Hand-authored diagnostic, explicit referents; not an empirical gold corpus."""
    records=[]; labels=[]
    def ep(title,text,items):
        i=len(records);records.append({'id':i,'title':title,'text':text})
        for s,e,k in items: labels.append({'pid':i,'surface':s,'label':e,'role':k})
    ep('Alice Rowan (writer)','Alice Rowan is a Canadian novelist. She writes historical fiction.', [('Alice Rowan','alice-writer','entity'),('She','alice-writer','reference')])
    ep('Alice Rowan (chemist)','Alice Rowan studies organic chemistry in London. She works at a laboratory.', [('Alice Rowan','alice-chemist','entity'),('She','alice-chemist','reference')])
    ep('The Silver Road','The novel The Silver Road was written by Alice Rowan, the Canadian novelist.', [('Alice Rowan','alice-writer','entity'),('The Silver Road','silver-road-novel','entity')])
    ep('The Silver Road (film)','The Silver Road is a film directed by Martin Hale.', [('The Silver Road','silver-road-film','entity'),('Martin Hale','martin-hale','entity')])
    ep('Martin Hale','Martin Hale directed the movie The Silver Road. He was born in Cork.', [('Martin Hale','martin-hale','entity'),('The Silver Road','silver-road-film','entity'),('He','martin-hale','reference')])
    ep('Daniel Edward Reed','Daniel Edward Reed teaches mathematics at Northbridge College.', [('Daniel Edward Reed','dan-reed','entity'),('Northbridge College','northbridge-college','entity')])
    ep('Northbridge College','Daniel E. Reed is a mathematics professor at Northbridge College. He also writes poetry.', [('Daniel E. Reed','dan-reed','entity'),('Northbridge College','northbridge-college','entity'),('He','dan-reed','reference')])
    ep('Daniel Reed (singer)','Daniel Reed is a singer who records jazz albums.', [('Daniel Reed','dan-reed-singer','entity')])
    ep('Northbridge','Northbridge is a town in Wales. It has a railway station.', [('Northbridge','northbridge-town','entity'),('It','northbridge-town','reference')])
    ep('Harbor Studio (company)','Harbor Studio is a software company. It was founded in 1990.', [('Harbor Studio','harbor-company','entity'),('It','harbor-company','reference'),('1990','literal','value')])
    ep('Harbor Studio (band)','Harbor Studio is a rock band. The band released its first album in 1990.', [('Harbor Studio','harbor-band','entity'),('1990','literal','value'),('first','descriptor','value')])
    ep('Blue Orchard','In the film Blue Orchard, director Elena Vale made her debut.', [('Blue Orchard','blue-orchard','entity'),('Elena Vale','elena-vale','entity'),('her','elena-vale','reference')])
    ep('Elena Vale','Elena Vale directed the film Blue Orchard. She later studied painting.', [('Elena Vale','elena-vale','entity'),('Blue Orchard','blue-orchard','entity'),('She','elena-vale','reference')])
    ep('Owen Marsh','Owen Marsh is a botanist. He studies orchids.', [('Owen Marsh','owen-marsh','entity'),('He','owen-marsh','reference')])
    ep('The Coastal Garden','Owen Marsh, the botanist, wrote The Coastal Garden.', [('Owen Marsh','owen-marsh','entity'),('The Coastal Garden','coastal-book','entity')])
    ep('National Research Council','The National Research Council (NRC) funded a telescope in 2010.', [('National Research Council','nrc','entity'),('NRC','nrc','entity'),('2010','literal','value')])
    ep('Research grant','The NRC, the National Research Council, funded a satellite.', [('NRC','nrc','entity'),('National Research Council','nrc','entity')])
    ep('Lena Park','Lena Park is a journalist. Her brother Noah Park is an engineer.', [('Lena Park','lena-park','entity'),('Her','lena-park','reference'),('Noah Park','noah-park','entity')])
    ep('Noah Park','Noah Park is an engineer. He designed a bridge.', [('Noah Park','noah-park','entity'),('He','noah-park','reference')])
    ep('River project','Engineer Noah Park and journalist Lena Park attended the opening.', [('Noah Park','noah-park','entity'),('Lena Park','lena-park','entity')])
    return records,labels


def contains(text,s):
    return bool(norm(s)) and f' {norm(s)} ' in f' {norm(text)} '


def match(m,s):
    return norm(m['surface'])==norm(s) or (m['start']<0 and base(m['surface'])==norm(s))


def evaluation_edges(dataset,questions,episodes):
    p={e['id']:e for e in episodes}; edges=[]; skipped=0
    if dataset=='musique':
        for q in questions:
            for hop in q['hops']:
                for d in hop['deps']:
                    source=q['hops'][d]; a,b=source['gold_pid'],hop['gold_pid']
                    if a==b:continue
                    edges.append({'qid':q['id'],'bridge':str(source['a']),'source':a,'target':b})
    else:
        # Ordered adjacent annotated triples, only unambiguous alignment of
        # endpoints to supporting episodes using observed endpoint strings.
        for q in questions:
            triples=q.get('evidences',[]); gold=q['gold_pids']
            for i,x in enumerate(triples):
                for j,y in enumerate(triples):
                    if i==j or norm(x[2])!=norm(y[0]):continue
                    def aligned(t):return [pid for pid in gold if all(contains(p[pid]['title']+' '+p[pid]['text'],s) for s in (t[0],t[2]))]
                    pairs=[(a,b) for a in aligned(x) for b in aligned(y) if a!=b]
                    if len(pairs)!=1: skipped+=1;continue
                    a,b=pairs[0];edges.append({'qid':q['id'],'bridge':str(x[2]),'source':a,'target':b})
    return edges,skipped


def bridge_metrics(rows,edges,episodes):
    by={r['pid']:r['mentions'] for r in rows};ep={p['id']:p for p in episodes}
    pairs=[];qs=defaultdict(list)
    for x in edges:
        a,b,s=x['source'],x['target'],x['bridge']
        if a not in by or b not in by:continue
        aa=[m for m in by[a] if match(m,s)];bb=[m for m in by[b] if match(m,s)]
        ca={e for m in aa for e in m['clusters']};cb={e for m in bb for e in m['clusters']}
        surface=all(contains(ep[i]['title']+' '+ep[i]['text'],s) for i in (a,b))
        v={'qid':x['qid'],'source':a,'target':b,'bridge':s,'surface_both':surface,'source_anchor':bool(aa),'target_anchor':bool(bb),
           'both_anchors':bool(aa and bb),'connected':bool(ca&cb),'shared':sorted(ca&cb)}
        pairs.append(v);qs[x['qid']].append(v['connected'])
    n=len(pairs)
    def mean(k,items=pairs):return sum(bool(x[k]) for x in items)/len(items) if items else None
    eligible=[x for x in pairs if x['surface_both']]
    return {'n_edges':n,'surface_both':mean('surface_both'),'source_anchor':mean('source_anchor'),'target_anchor':mean('target_anchor'),
            'both_anchors':mean('both_anchors'),'connected':mean('connected'),'eligible_edges':len(eligible),
            'connected_given_text':mean('connected',eligible),'n_chain_questions':len(qs),
            'complete_chain':sum(all(v) for v in qs.values())/len(qs) if qs else None},pairs


def challenge_metrics(rows,labels):
    by={r['pid']:r['mentions'] for r in rows}; found=[]
    for label in labels:
        if label['pid'] not in by:continue
        ms=[m for m in by[label['pid']] if m['start']>=0 and match(m,label['surface'])]
        cs={e for m in ms for e in m['clusters']}
        found.append({**label,'present':bool(ms),'clusters':cs})
    es=[x for x in found if x['role']=='entity'];tp=fp=fn=hard=hard_fp=0
    for i,a in enumerate(es):
        for b in es[i+1:]:
            if a['pid']==b['pid']:continue
            gold=a['label']==b['label'];pred=bool(a['clusters']&b['clusters'])
            tp+=gold and pred;fp+=not gold and pred;fn+=gold and not pred
            if not gold and name_score(a['surface'],b['surface'])>=.50:hard+=1;hard_fp+=pred
    pre=tp/(tp+fp) if tp+fp else None;rec=tp/(tp+fn) if tp+fn else None
    refs=[x for x in found if x['role']=='reference'];good=0
    for r in refs:
        targets=set().union(*(x['clusters'] for x in es if x['pid']==r['pid'] and x['label']==r['label']))
        good+=bool(r['clusters']&targets)
    values=[x for x in found if x['role']=='value'];presentvalues=[x for x in values if x['present']]
    return {'named_mentions':len(es),'named_coverage':sum(x['present'] for x in es)/len(es) if es else None,
            'pair_tp':tp,'pair_fp':fp,'pair_fn':fn,'pair_precision':pre,'pair_recall':rec,
            'pair_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            'hard_negative_pairs':hard,'hard_negative_false_links':hard_fp,
            'reference_n':len(refs),'reference_accuracy':good/len(refs) if refs else None,
            'value_n':len(values),'value_coverage':len(presentvalues)/len(values) if values else None,
            'value_globalized':sum(bool(x['clusters']) for x in presentvalues)},[{**x,'clusters':sorted(x['clusters'])} for x in found]


def structure_metrics(rows):
    ms=[m for r in rows for m in r['mentions']]; cs=defaultdict(set); roles=Counter()
    for m in ms:
        roles[m['role']]+=1
        for c in m['clusters']:cs[c].add(m['pid'])
    return {'episodes':len(rows),'mentions':len(ms),'clusters':len(cs),'roles':dict(roles),
            'nonreferential_globalized':sum(m['role'] in ('value','descriptor') and bool(m['clusters']) for m in ms),
            'multi_cluster_mentions':sum(len(m['clusters'])>1 for m in ms),
            'cross_episode_disks':sum(len(v)>1 for v in cs.values()),'largest_disk':max(map(len,cs.values()),default=0),
            'unresolved':sum(m.get('decision')=='UNCERTAIN' for m in ms)}

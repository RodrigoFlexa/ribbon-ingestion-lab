"""Evaluation never feeds back into construction. Partial arms show progress only."""
from collections import Counter,defaultdict
import argparse, random
from pathlib import Path
from data import load
from storage import atomic,journal
from ingestion import norm,base
from ingestion_eval import match,bridge_metrics,challenge_metrics,structure_metrics

def filtered(rows):
    return [dict(r,mentions=[m for m in r['mentions'] if m.get('annotation')!='rejected']) for r in rows]

def bridge_audit(rows, details, raw_rows=None):
    by={r['pid']:r['mentions'] for r in rows}; order={r['pid']:i for i,r in enumerate(rows)}
    originals={r['pid']:r['mentions'] for r in (raw_rows or rows)}
    soft=defaultdict(set);alias=defaultdict(set)
    for r in rows:
        for m in r['mentions']:
            if m['role']!='entity':continue
            for c in m['clusters']:
                for s in m.get('soft_candidates',[]):
                    if c!=s:soft[c].add(s);soft[s].add(c)
                for n in (norm(m['surface']),base(m['surface'])):
                    if n:alias[n].add(c)
    count=Counter()
    for d in details:
        old,new=sorted((d['source'],d['target']),key=order.get);s=d['bridge']
        a=[m for m in by[old] if m['role']=='entity' and match(m,s)];b=[m for m in by[new] if m['role']=='entity' and match(m,s)]
        left={c for m in a for c in m['clusters']};right={c for m in b for c in m['clusters']}
        cand={c['id'] for m in b for c in m.get('candidates',[]) if isinstance(c,dict)}
        available=bool(left&cand);strict=bool(left&right);reachable=strict or any(soft[c]&right for c in left)
        raw_a=[m for m in originals[old] if match(m,s)];raw_b=[m for m in originals[new] if match(m,s)]
        both_proposals=bool([m for m in raw_a if m['kind']!='llm_add'] and [m for m in raw_b if m['kind']!='llm_add'])
        reason=('surface_missing' if not d['surface_both'] and not (a and b) else
                'rejected_or_nonentity' if not (a and b) and raw_a and raw_b else 'missing_entity_anchor' if not (a and b) else
                'connected' if strict else 'candidate_missing' if not available else 'candidate_not_linked')
        count[reason]+=1;count['both_entity_anchors']+=bool(a and b)
        count['candidate_available']+=available;count['strict_entity']+=strict;count['soft_or_strict']+=reachable
        count['both_raw_spans']+=bool(raw_a and raw_b);count['both_nonadded_proposals']+=both_proposals
        d.update(candidate_available=available,strict_entity=strict,soft_or_strict=reachable,failure_stage=reason,
                 both_raw_spans=bool(raw_a and raw_b),both_nonadded_proposals=both_proposals)
    n=len(details)
    return {'counts':dict(count),'candidate_availability_given_both_entity_anchors':count['candidate_available']/count['both_entity_anchors'] if count['both_entity_anchors'] else None,
            'strict_entity':count['strict_entity']/n if n else None,'soft_or_strict':count['soft_or_strict']/n if n else None,
            'mean_alias_fanout':sum(map(len,alias.values()))/max(1,len(alias)), 'largest_alias_bucket':max(map(len,alias.values()),default=0)}

def paired_ci(a,b,seed=71,reps=1000):
    aa=defaultdict(list);bb=defaultdict(list)
    for x in a:aa[x['qid']].append(int(x['connected']))
    for x in b:bb[x['qid']].append(int(x['connected']))
    if aa.keys()!=bb.keys() or not aa:return None
    vals=[sum(aa[k])/len(aa[k])-sum(bb[k])/len(bb[k]) for k in sorted(aa)]
    rng=random.Random(seed);samples=sorted(sum(rng.choices(vals,k=len(vals)))/len(vals) for _ in range(reps))
    return {'mean_question_delta':sum(vals)/len(vals),'lo95':samples[int(.025*reps)],'hi95':samples[int(.975*reps)],'n_questions':len(vals)}

def make_report(out,write=True):
    out=Path(out);cfg=load(out/'config.json');inputs=load(out/'inputs.json');labels=load(out/'evaluation_labels.json')
    summary={};lines=['RIBBON INGESTION LAB | intrinsic quality, NOT retrieval or QA F1','']
    def pct(x):return '-' if x is None else f'{100*x:.1f}'
    for ds,eps in inputs.items():
        summary[ds]={};all_details={};lines.append(f'{ds}: {len(eps)} episodes')
        if ds=='challenge':lines.append(f'{"method":26s} {"done":>9} {"P":>6} {"R":>6} {"F1":>6} {"coref":>6} {"named":>6} {"calls":>7} {"tokens":>11}')
        else:lines.append(f'{"method":26s} {"done":>9} {"anchor2":>8} {"bridge":>8} {"chain":>7} {"soft":>7} {"cand%":>7} {"calls":>7} {"tokens":>11}')
        for m in cfg['methods']:
            rows=journal(out/ds/m/'episodes.jsonl');ids=[p['id'] for p in eps]
            if [r['pid'] for r in rows]!=ids[:len(rows)]:raise RuntimeError(f'Invalid order {ds}/{m}')
            complete=len(rows)==len(eps);cost=Counter();diag=Counter()
            for r in rows:cost.update(r.get('cost',{}));diag.update(r.get('stats',{}))
            quality={};audit={};details=[]
            if complete:
                if ds=='challenge':quality,details=challenge_metrics(filtered(rows),labels[ds]['labels'])
                else:
                    quality,details=bridge_metrics(filtered(rows),labels[ds]['edges'],eps);audit=bridge_audit(filtered(rows),details,rows)
                    if m=='legacy':audit['candidate_availability_given_both_entity_anchors']=None
                    all_details[m]=details
                if write:atomic(out/ds/m/'evaluation.json',{'quality':quality,'audit':audit,'records':details})
            summary[ds][m]={'complete':complete,'progress':len(rows),'expected':len(eps),'quality':quality,'audit':audit,
                           'cost':dict(cost),'diagnostics':dict(diag),'structure':structure_metrics(filtered(rows)),
                           'seconds':sum(r.get('seconds',0) for r in rows)}
            p=f'{m:26s} {len(rows):4d}/{len(eps):<4d}'
            keys=('pair_precision','pair_recall','pair_f1','reference_accuracy','named_coverage') if ds=='challenge' else ('both_anchors','connected','complete_chain')
            s=' '.join(f'{pct(quality.get(k)):>7}' for k in keys)
            if ds!='challenge':s+=' '+f'{pct(audit.get("soft_or_strict")):>7} {pct(audit.get("candidate_availability_given_both_entity_anchors")):>7}'
            lines.append(p+' '+s+f' {cost["llm_calls"]:7d} {cost["prompt_tokens"]+cost["output_tokens"]:11d}')
        for base_method in ('legacy','anchored_short'):
            if base_method in all_details:
                for m,details in all_details.items():
                    if m!=base_method:summary[ds][m].setdefault('paired_question_bootstrap',{})[base_method]=paired_ci(details,all_details[base_method])
        lines.append('')
    lines+=['P/R/F1 = controlled identity probes only (not QA). Bridge = old shared-disk proxy; not identity precision.',
            'Soft = entity-only hard link or ONE unconfirmed transition. cand% = availability conditional on both entity anchors; legacy has no candidate stage.',
            'LLM calls/token counts are logical incl. cache; physical calls/tokens separately in summary.json.',
            'Only complete cohorts are scored; paired bootstrap is clustered by annotated question, not independent edges.']
    if write:
        atomic(out/'summary.json',summary)
        tmp=out/'comparison.tmp';tmp.write_text('\n'.join(lines)+'\n',encoding='utf8');tmp.replace(out/'comparison.txt')
    return '\n'.join(lines)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();print(make_report(a.out,False))

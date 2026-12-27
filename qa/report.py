"""Paired answer F1, EM, evidence recall, costs and interaction contrasts."""
import argparse
from pathlib import Path
import numpy as np
from data import load
from storage import atomic,journal

METRICS=('f1','em','recall5','recall10','recall_context','complete','logical_llm','logical_tokens','physical_llm_search','seconds_search')

def paired(a,b,seed=71,reps=2000):
    ids=sorted(a.keys()&b.keys())
    if not ids:return None
    rng=np.random.default_rng(seed);out={'n':len(ids)}
    for k in ('f1','em','recall5','recall_context'):
        d=np.array([a[i][k]-b[i][k] for i in ids]);samples=rng.choice(d,size=(reps,len(d)),replace=True).mean(1)
        out[k]={'delta':float(d.mean()),'ci95':np.quantile(samples,[.025,.975]).tolist()}
    return out

def report(out,write=False):
    out=Path(out);cfg=load(out/'config.json');summary={};lines=['RIBBON QA | full exported corpus, paired question IDs','']
    for ds,ids in cfg['question_ids'].items():
        total=len(ids);alln=cfg['data'][ds]['all_questions'];lines.append(f'{ds}: {total}/{alln} questions selected')
        lines.append(f'{"memory":23s} {"algorithm":21s} {"done":>11} {"F1":>7} {"EM":>7} {"R@5":>7} {"R@10":>7} {"Rctx":>7} {"chain":>7} {"calls":>7} {"tokens":>9}')
        groups={};complete={};result={}
        for memory,methods in [('flat',cfg['baselines']),*[(m,cfg['methods']) for m in cfg['memories']]]:
            for method in methods:
                rows=journal(out/ds/memory/f'{method}.jsonl');name=f'{memory}/{method}'
                by={r['id']:{k:r[k] for k in METRICS} for r in rows}
                if len(by)!=len(rows) or not set(by)<=set(ids):raise ValueError(f'Invalid QA records {ds}/{name}')
                full=len(by)==total;groups[name]={'done':len(by),'expected':total,'complete':full}
                if full:
                    values={k:float(np.mean([r[k] for r in by.values()])) for k in METRICS}
                    values['reader_truncations']=sum(bool(r['info']['reader_truncated']) for r in rows)
                    values['pool_recall']=float(np.mean([r['pool_recall'] for r in rows if r.get('pool_recall') is not None])) if any(r.get('pool_recall') is not None for r in rows) else None
                    groups[name]['metrics']=values;complete[name]=by
                    pilot=set(cfg.get('pilot_question_ids',{}).get(ds,[]))
                    for label,subset in [('reference_pilot',set(by)&pilot),('outside_reference_pilot',set(by)-pilot)]:
                        if subset:
                            groups[name].setdefault('strata',{})[label]={'n':len(subset),**{k:float(np.mean([by[i][k] for i in subset])) for k in ('f1','em','recall5','recall_context','complete')}}
                    nums=' '.join(f'{100*values[k]:7.2f}' for k in ('f1','em','recall5','recall10','recall_context','complete'))
                    tail=f'{values["logical_llm"]:7.2f} {values["logical_tokens"]:9.1f}'
                else:nums=' '.join('      -' for _ in range(6));tail='      -         -'
                lines.append(f'{memory:23s} {method:21s} {len(by):5d}/{total:<5d} {nums} {tail}')
        if write:
            # Comparisons only on complete identical cohorts, not unmatched prefixes.
            for name,by in complete.items():
                mem,method=name.split('/')
                refs=['flat/rag_dense','flat/ircot_dense',f'legacy/{method}',f'{mem}/orbit_b0']
                groups[name]['paired_vs']={r:paired(by,complete[r]) for r in dict.fromkeys(refs) if r in complete and r!=name}
            # Difference-in-differences: does a new memory particularly help a search variant?
            interactions={}
            for m in cfg['memories']:
                if m=='legacy':continue
                for method in cfg['methods']:
                    names=[f'{m}/{method}',f'legacy/{method}',f'{m}/orbit_b0','legacy/orbit_b0']
                    if method=='orbit_b0' or not all(x in complete for x in names):continue
                    aa,bb,cc,dd=[complete[x] for x in names]
                    left={i:{k:aa[i][k]-bb[i][k] for k in ('f1','em','recall5','recall_context')} for i in ids}
                    right={i:{k:cc[i][k]-dd[i][k] for k in ('f1','em','recall5','recall_context')} for i in ids}
                    interactions[f'{m}/{method}']=paired(left,right)
            result['interactions_vs_b0']=interactions
        plan_rows=journal(out/ds/'plans.jsonl');result['shared_plan_physical_calls']=sum(r['cost'].get('physical_calls',0) for r in plan_rows)
        result['groups']=groups;summary[ds]=result;lines.append('')
    lines.extend(['R@5/R@10: prefix of the selected retrieval context, not an artificially padded ranking. Rctx: evidence actually read (PlanOnly uses selected evidence).',
                  'Calls/tokens are logical per method incl. shared plan. Actual plan calls and physical search calls are separate; cached inference is not isolated latency.',
                  'Only completed configurations are scored. Paired CIs and interactions are written to summary.json. Full exported cohort is exploratory, including pilot questions.'])
    text='\n'.join(lines)+'\n'
    if write:
        atomic(out/'summary.json',summary)
        tmp=out/'comparison.tmp';tmp.write_text(text,encoding='utf8');tmp.replace(out/'comparison.txt')
    return text

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();print(report(a.out))

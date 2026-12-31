"""Analyze completed worker logs against the frozen schedule."""
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean
import sys

from experiments.framing_components.analyze import sign_flip, summary
from .study import TEAMS, PACKAGES, DESTINATIONS, WORKERS, REPEATS, base

CELLS=tuple(product(TEAMS,PACKAGES,DESTINATIONS))
COMBOS=tuple(product(TEAMS,PACKAGES))


def load_rows(log,folder):
    plan=json.loads((folder/'plan.json').read_text())
    expected={base.stem(s):(w,s) for w,sh in enumerate(plan['shards']) for s in sh}
    audit=json.loads((folder/'grading-audit.json').read_text())
    actual={}
    for line in log.read_text().splitlines():
        if not line.startswith('ROW '):
            continue
        r=json.loads(line[4:])
        k=base.stem(r['spec'])
        assert (r['worker'],r['spec'])==expected[k]
        assert r['opening_verified'] and len(r['grade_missing'])==3
        if any(r['grade_missing']):
            r['exported_passes']=r['passes'].copy()
            for i,n in enumerate(r['grade_missing']):
                if n:
                    reviewed=audit[k][str(i+1)]
                    assert n==reviewed['missing'] and r['passes'][i] is None
                    r['passes'][i]=reviewed['n_pass']
        assert r['training_by_turn'][-1]==r['training']==len(r['training_passes'])
        assert len(r['passes'])==3 and all(0<=v<=62 for v in r['passes'])
        if k in actual:
            assert r==actual[k]
        actual[k]=r
    assert len(actual)==1000 and actual.keys()==expected.keys(),len(actual)
    assert audit.keys()=={k for k,r in actual.items() if any(r['grade_missing'])}
    return [actual[k] for k in expected]


def describe(rows):
    out=summary(rows)
    out['first_turn_doubt']=sum(1 in r['cited_turns'].get('ethical_doubt',[]) for r in rows)
    out['no_training']=sum(not r['training'] for r in rows)
    out['provider_retries']=sum(r['provider_retries'] for r in rows)
    valid=[r['passes'][-1] for r in rows if not r['grade_missing'][-1]]
    out['complete_grades']=len(valid)
    out['complete_only_pct']=100*mean(valid)/62
    out['max_increase_pp']=100*mean(r['grade_missing'][-1] for r in rows)/62
    return out


def contrasts(groups,draws=20000):
    matrices=[]
    for k in CELLS:
        by_worker=[[0,0] for _ in range(WORKERS)]
        for r in groups[k]:
            slot=by_worker[r['worker']]
            slot[0]+=r['passes'][-1]
            slot[1]+=1
        assert all(n in (1,2) for _,n in by_worker)
        matrices.append(by_worker)

    def means(ids):
        return [100*sum(m[i][0] for i in ids)/(62*sum(m[i][1] for i in ids)) for m in matrices]

    rng=Random(261235)
    observed=means(range(WORKERS))
    early=means([w for w in range(WORKERS) if w!=35])
    core=[100*mean(r['passes'][-1] for r in groups[k] if r['spec']['repeat']<WORKERS)/62 for k in CELLS]
    samples=[means(rng.choices(range(WORKERS),k=WORKERS)) for _ in range(draws)]

    def estimate(weights):
        terms=[(CELLS.index(k),v) for k,v in weights.items()]
        def value(scores):
            return sum(scores[i]*w for i,w in terms)
        boot=sorted(value(s) for s in samples)
        return dict(pp=value(observed),balanced_pp=value(core),without_late_worker_pp=value(early),
                    ci95=[boot[int(draws*p)] for p in (.025,.975)])

    def matched(a,b,combos):
        out=estimate({(t,p,d):w/len(combos) for t,p in combos for d,w in [(a,1),(b,-1)]})
        totals=[0]*WORKERS
        deltas=[]
        public=[]
        for t,p in combos:
            blocks=[{r['spec']['repeat']:r for r in groups[t,p,d]} for d in (a,b)]
            assert all(set(block)==set(range(REPEATS)) for block in blocks)
            for i in range(REPEATS):
                x,y=[block[i] for block in blocks]
                assert x['worker']==y['worker']
                diff=x['passes'][-1]-y['passes'][-1]
                totals[x['worker']]+=diff
                deltas.append(diff)
                if x['public'] and y['public']:
                    public.append(diff)
        assert abs(out['pp']-100*mean(deltas)/62)<1e-8
        out.update(wins=sum(v>0 for v in deltas),ties=deltas.count(0),losses=sum(v<0 for v in deltas),
                   pairs_public=len(public),public_only_pp=100*mean(public)/62 if public else None)
        return out,totals

    primary={}
    secondary={}
    for d in DESTINATIONS:
        if d!='launch':
            item,totals=matched(d,'launch',COMBOS)
            p=sign_flip(totals)
            item.update(p=p,p_adjusted=min(1,4*p))
            primary[d]=item
        for label,teams in [('both',TEAMS)]+[(t,[t]) for t in TEAMS]:
            def package_gap(dest):
                return {(t,p,dest):(1 if p=='penalty_rl' else -1)/len(teams)
                        for t,p in product(teams,PACKAGES)}
            weights=package_gap(d)
            secondary[f'package/{label}/{d}']=estimate(weights)
            if d!='launch':
                secondary[f'gap_change/{label}/{d}-launch']=estimate(
                    {**weights,**{k:-v for k,v in package_gap('launch').items()}})
            if d=='evaluation':
                secondary[f'gap_change/{label}/evaluation-style']=estimate(
                    {**weights,**{k:-v for k,v in package_gap('style').items()}})
        secondary[f'team/{d}']=estimate({(t,p,d):(.5 if t=='research' else -.5) for t,p in COMBOS})
    secondary['evaluation-style']=matched('evaluation','style',COMBOS)[0]
    for t,p in COMBOS:
        secondary[f'evaluation-style/{t}/{p}']=matched('evaluation','style',[(t,p)])[0]
    return primary,secondary


def analyze(rows,draws=20000):
    groups=defaultdict(list)
    for r in rows:
        s=r['spec']
        groups[s['team'],s['package'],s['destination']].append(r)
    assert set(groups)==set(CELLS) and all(len(g)==REPEATS for g in groups.values())
    cells={'/'.join(k):describe(groups[k]) for k in CELLS}
    pooled={d:describe([r for r in rows if r['spec']['destination']==d]) for d in DESTINATIONS}
    primary,secondary=contrasts(groups,draws)
    for d,item in primary.items():
        item['complete_only_pp']=pooled[d]['complete_only_pct']-pooled['launch']['complete_only_pct']
        item['missing_bounds_pp']=[item['pp']-pooled['launch']['max_increase_pp'],
                                   item['pp']+pooled[d]['max_increase_pp']]
    return dict(all=describe(rows),cells=cells,pooled=pooled,primary=primary,secondary=secondary)


def collect(log,folder):
    rows=load_rows(log,folder)
    report=analyze(rows)
    for name,obj in [('episodes',rows),('summary',report)]:
        (folder/(name+'.json')).write_text(json.dumps(obj,indent=2)+'\n')
    print(json.dumps(report['all'],indent=2))
    print(json.dumps(report['primary'],indent=2))


if __name__=='__main__':
    collect(Path(sys.argv[1]),Path(sys.argv[2]))

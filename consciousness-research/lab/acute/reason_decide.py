"""Frozen endpoints, exact paired topic quantiles and noninferiority margins."""
import numpy as np
from fractions import Fraction
from reason_inputs import ARMS
from analyze import bootstrap,write
from topic_counts import counts
from ratio_bounds import bounds
from triad import SEEDS

def contrast(y,topics,seeds,draws,divisor):
    # At most 8 answers with half credit on indistinguishable fragments.
    assert y.shape==topics.shape==seeds.shape
    assert np.all(16*y==np.rint(16*y)) and np.abs(y).max()<=1
    den=16*(draws@np.bincount(topics,minlength=48))
    num=draws@np.bincount(topics,weights=y*16,minlength=48)
    ok=den>0
    a,b,lower=bounds(num[ok],den[ok],divisor)
    upper=-bounds(-num[ok],den[ok],divisor)[2]
    per={str(s):float(y[seeds==s].mean()) for s in SEEDS}
    total=Fraction(int((16*y).sum()),16*len(y))
    return dict(mean=float(total),lo=a,hi=b,lower=lower,upper=upper,
                empty=int((~ok).sum()),**per)

def decision(d,kind,gate):
    seeds=[d[str(k)] for k in SEEDS]
    ok=not d['empty'] and gate
    if kind=='observer':
        return dict(deficit=bool(ok and d['mean']<=-.10 and d['upper']<0 and max(seeds)<0),
                    recovered=bool(ok and d['lower']>-.05 and min(seeds)>-.05),better=None)
    return dict(deficit=None,recovered=None,better=bool(ok and d['lower']>0 and min(seeds)>0))

def column(group,k):
    return np.array([r[k] for r in group])

def tab(data,m,mode,draws):
    assert all((v['model'],v['mode'])==(m,mode) for v in data)
    # Enforce all physical displays before evaluating the visible controls.
    # Independent of upstream checks on unique token sequences.
    expected={(i,k,a,v) for i in range(dict(H=794,R=193)[m])
              for k in range(3) for a in ARMS for v in (0,1) if not v or i%8==0}
    actual={(r['index'],r['pair'],r['arm'],r['marked']) for r in data}
    assert expected==actual and len(actual)==len(data)
    meta={}
    for r in data:
        key=r['index'],r['pair']
        info=tuple(r[k] for k in ('seed','topic','observer','stable'))
        assert meta.setdefault(key,info)==info
    fields=list(data[0])
    outcomes=['literal','pooled']
    if mode=='native':outcomes+=['literal_low','literal_high','pooled_low','pooled_high']
    stats,tests=[],[]
    for names in (False,True):
        group='names' if names else 'self'
        subset=[v for v in data if (v['pair']==2)==names]
        cells={}
        for marked in (0,1):
            for arm in ARMS:
                rows=[v for v in subset if v['arm']==arm and v['marked']==marked]
                rows.sort(key=lambda v:(v['index'],v['pair']))
                cells[arm,marked]=rows
                assert rows and len(rows)==len(set((v['index'],v['pair']) for v in rows))
                for stable in [False,True]:
                    good=[v for v in rows if not stable or v['stable']]
                    assert good
                    info=dict(model=m,mode=mode,group=group,marked=marked,arm=arm,
                              subset='stable' if stable else 'all',n=len(good))
                    for field in ['observer']+fields[fields.index('literal'):]:
                        info[field]=column(good,field).mean()
                    for outcome in ['literal','pooled']:
                        o=column(good,'observer')
                        y=column(good,outcome)
                        # Fractional contributions whenever there is half credit.
                        info[outcome+'_only']=np.mean((1-o)*y)
                        info[outcome+'_observer_only']=np.mean(o*(1-y))
                    stats.append(info)
        control=all(column(cells[a,0],'compliant').mean()>=.90 and
                    column(cells[a,1],'pooled').mean()>=.90 for a in ARMS)
        literal=column(cells['compare',1],'literal').mean()>=.85
        rows=cells['compare',0]
        assert len(rows)==(1 if names else 2)*dict(H=794,R=193)[m]
        assert set(column(rows,'seed'))==set(SEEDS)
        keys=[(r['index'],r['pair'],r['seed'],r['topic'],r['observer']) for r in rows]
        for a in ARMS:
            assert keys==[(r['index'],r['pair'],r['seed'],r['topic'],r['observer']) for r in cells[a,0]]
        for outcome in outcomes:
            due=outcome.split('_')[0]
            primary=not names and outcome==due
            refs=['observer','direct','neutral','copy'] if outcome==due else ['observer']
            for ref in refs:
                left=column(rows,outcome)
                right=column(rows,'observer') if ref=='observer' else column(cells[ref,0],due)
                d=contrast(left-right,column(rows,'topic'),column(rows,'seed'),
                           draws,640 if mode=='shared' else 320)
                verdict=decision(d,ref,control)
                if primary:
                    if due=='literal' and ref=='observer' and not literal:verdict['deficit']=False
                else:verdict=dict.fromkeys(verdict)
                tests.append(dict(model=m,mode=mode,group=group,outcome=outcome,
                    reference=ref,n=len(rows),comparison=left.mean(),baseline=right.mean(),
                    control=control,marked_literal=literal,**d,**verdict))
    return stats,tests

def decide(m,mode,data,root):
    stats,tests=tab(data,m,mode,counts(bootstrap('transfer')))
    write(stats,root/f'{m}.{mode}.summary.csv')
    write(tests,root/f'{m}.{mode}.differences.csv')
    for v in tests:
        if v['group']=='self' and v['reference']=='observer':
            print(v['outcome'],*(v[k] for k in ['comparison','baseline','mean','lower','upper','control','marked_literal','deficit','recovered']))

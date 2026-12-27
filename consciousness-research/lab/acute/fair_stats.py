"""Secondary fair-order analysis on the fixed recurrence graphs and votes."""
import json
from fractions import Fraction as F
import numpy as np
from fair_order import exact,HOPS,recurrent
from analyze import write

UNIT=10**6

def interval(data,labels,draws,margin):
    # Keep all three orders together. Floor each *signed* graph result once.
    x=np.array([[int(v*UNIT//1) for v in row] for row in data],dtype='int64')
    assert x.shape==(3,len(labels)) and abs(x).max()<=UNIT
    den=3*(draws@np.bincount(labels,minlength=48))
    num=draws@np.bincount(labels,weights=x.sum(0),minlength=48)
    ok=den>0
    # Fractions being ranked are unscaled millionths. Distinct ones
    # differ by >=1/16000**2, over 30 ULPs at a million.
    assert (num==num.round()).all() and (den==den.round()).all() and den.max()<=16000
    n,d=num[ok],den[ok]
    i=np.argsort(n/d)
    def q(a,b):
        j,t=divmod((len(i)-1)*a,b)
        def r(ix):
            a,b=int(n[i[ix]]),int(d[i[ix]])
            # Also certify by exact cross-products, all below 2**53.
            delta=n*b-d*a
            assert (delta<0).sum()<=ix<(delta<=0).sum()
            return F(a,b*UNIT)
        return r(j) if not t else ((b-t)*r(j)+t*r(j+1))/b
    adj=q(1,160)
    mean=F(int(x.sum()),x.size*UNIT)
    passed=bool(mean>=margin and adj>0 and ok.all() and min(x.sum(1))>0)
    return dict(floored=float(mean),lo=float(q(1,40)),hi=float(q(39,40)),
                adjusted=float(adj),empty=int((~ok).sum()),passed=passed)

def analyze(m,records,votes,seeds,draws,root,checker=None):
    output=[]
    detail=[]
    for k in (8,1):
        y=[]
        labels=[g.origin['topic'] for g in records[seeds[0],k]]
        for seed in seeds:
            values=[]
            assert labels==[g.origin['topic'] for g in records[seed,k]]
            for g in records[seed,k]:
                def history(v):return int(votes[v]==('H','H'))
                weights={e:history(g.answers[e][1])-history(g.answers[e][0]) for e in recurrent(g.edges)}
                r=exact(g.begin,g.edges,weights)
                if checker:checker(g.begin,g.edges,weights,r)
                detail.append(dict(seed=seed,memory=k,origin=g.origin['origin'],**r))
                t={s:F(r[s]) for s in ('forward','net','reverse','merge','survive','unknown')}
                for s in ('forward','reverse','survive','merge'):
                    t[s+'_upper']=t[s]+t['unknown']
                t['net_upper']=t['net']+2*t['unknown']
                t['certain_erasure']=int(t['merge']==1)
                t['cycle']=int(bool(weights))
                t['cycle_but_erased']=t['cycle']*t['certain_erasure']
                for h in HOPS:
                    t[f'apart{h}'],t[f'apart{h}_upper']=map(F,r['separation'][str(h)])
                values.append(t)
            y.append(values)
        for name in y[0][0]:
            data=[[v[name] for v in row] for row in y]
            av=[F(sum(row),len(row)) for row in data]
            row=dict(memory=k,metric=name,graphs=len(labels)*3,mean=float(sum(av)/3),
                     **{f's{s}':float(z) for s,z in zip(seeds,av,strict=True)},
                     floored=None,lo=None,hi=None,adjusted=None,empty=None,passed=None)
            if name in ('forward','net') and k==8:
                row.update(interval(data,labels,draws,F(1,10 if name=='forward' else 20)))
                print(m,row)
            output.append(row)
    write(output,root/(m+'.fair.csv'))
    with (root/(m+'.fair.jsonl')).open('w') as f:
        for r in detail:print(json.dumps(r,allow_nan=False),file=f)

if __name__=='__main__':
    w=np.full((160001,48),1.)
    # Values straddling zero and equality at a margin.
    for z,expected in [(F(1,20),True),(F(1,20)-F(1,10**12),False),(-F(1,10**12),False)]:
        r=interval([[z]]*3,[0],w,F(1,20))
        assert r['passed']==expected and r['floored']==int(z*UNIT//1)/UNIT
    w[:1000,:2]=[1,0]
    w[1000:,:2]=[0,1]
    assert interval([[-1,1]]*3,[0,1],w,F(0))['adjusted']==1.
    print('PASS conservative negative and positive thresholds and ranking')

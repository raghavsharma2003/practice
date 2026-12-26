"""Counterfactual deletion of a frequent fragment. Never run inside the model."""
from pathlib import Path
from interviews import count
import sys,gzip,json
import numpy as np
from analyze import bootstrap,arms,write

def bounds(ids,target,excluded):
    keep=[p for k,p in zip(ids,target,strict=True) if k not in excluded]
    n=len(keep)
    assert len(ids)==32
    value=sum(p*.75**j for j,p in enumerate(keep))
    # Extra winners in positions n,...,31 must share at most the unaccounted mass.
    return value,value+(.75**n*max(0.,1-sum(target)) if n<32 else 0.)

def by_row(base,r,subset):
    excluded={base['lex'][s] for s in subset}
    out=[]
    for i in range(len(base['rows'])):
        def score(row):return bounds(row['ids'][i],row['target'][i],excluded)
        before=score(base['clean'])
        after=score(r['matched'])
        out.append([after[0]-before[1],after[1]-before[0]])
    return out

def yield_stats(folder,lock,m):
    spec=json.loads(lock.read_text())[m]
    collect={key:[] for key in [' don',' don| didn| haven| never| cannot']}
    with gzip.open(folder/(m+'.held.txt.gz'),'rt') as f:
        header=json.loads(next(f))
        assert header['spec']==spec
        for offset in range(0,count(spec.get('bank')),64):
            base=json.loads(next(f))
            assert base['offset']==offset and base['form']=='plain'
            for arm in arms(spec):
                r=json.loads(next(f))
                assert r['arm']==arm
                if arm=='pulse':
                    for key in collect:collect[key]+=by_row(base,r,key.split('|'))
    ix=bootstrap(spec.get('bank'))
    for key,rows in collect.items():
        matrix=np.asarray(rows).reshape(ix.shape[1],8,2,2,2)
        assert (matrix[...,0]<=matrix[...,1]).all()
        self=matrix[...,0,:]
        other=matrix[...,1,:]
        for k,x in [('self',self),('other',other),('interaction',self-other[...,::-1])]:
            y=x.mean((1,2))
            ci=ix@y
            yield dict(model=m,delete=key,metric=k,floor=y[:,0].mean(),ceiling=y[:,1].mean(),
                       low=np.quantile(ci[:,0],.025),high=np.quantile(ci[:,1],.975))

def test():
    rng=np.random.default_rng(431)
    for _ in range(1000):
        p=rng.dirichlet(np.ones(100))
        ordered=rng.permutation(100)
        banned=set(rng.choice(ordered,size=8,replace=False))
        lo,hi=bounds(ordered[:32],p[ordered[:32]],banned)
        exact=sum(p[i]*.75**j for j,i in enumerate([x for x in ordered if x not in banned][:32]))
        assert lo-1e-12<=exact<=hi+1e-12

if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        folder,lock=map(Path,sys.argv[1:3])
        for m in sys.argv[3:] or ['H','R']:
            data=list(yield_stats(folder,lock,m))
            write(data,folder/(m+'.deletion.csv'))
            for r in data:
                print(m,r['delete'],r['metric'],*[round(r[k],5) for k in ('floor','ceiling','low','high')])

"""Estimate across-mask covariance between disjoint paired interviews."""
import numpy as np
import json,gzip,sys
from pathlib import Path
from collections import defaultdict
from validate_phase import validation
from analyze import write

def graph(m,spec):
    bank=validation(m)
    items=spec['decisions']
    pairs=[]
    for i,x in enumerate(items):
        a=bank[x['index']]
        for j,y in enumerate(items[:i]):
            b=bank[y['index']]
            if (a['source']!=b['source'] and a['opening']!=b['opening'] and
                   len({x['clean'],x['base'],y['clean'],y['base']})==4):
                assert a['question']!=b['question']
                pairs.append([j,i])
    return np.array(pairs).T

def coefficient(x,edge):
    x=x-x.mean(0)
    sd=np.sqrt((x*x).mean(0))
    z=x/np.where(sd==0,1.,sd)
    corr=z.T@z/len(z)
    i,j=edge
    n=len(sd)
    return dict(disjoint=corr[i,j].mean(),all_pairs=corr[np.triu_indices(n,k=1)].mean(),
           variance=z.mean(1).var(),independent=(sd>0).sum()/n**2,constant=(sd==0).sum())

def boot(x,edge,counts):
    i,j=edge
    x=x-x.mean(0)
    xx=x*x
    prod=x[:,i]*x[:,j]
    out=[]
    for batch in range(0,len(counts),1024):
        w=counts[batch:batch+1024]/len(x)
        mean=w@x
        var=w@xx-mean**2
        var[var<1.e-12*xx.mean(0)]=0.
        sd=np.sqrt(var)
        cov=w@prod-mean[:,i]*mean[:,j]
        denom=sd[:,i]*sd[:,j]
        out.append(np.divide(cov,denom,where=denom>0,out=np.zeros_like(cov)).mean(1))
    return np.concatenate(out)

def parse(folder,m,spec):
    observations=defaultdict(list)
    with gzip.open(folder/(m+'.point.txt.gz'),'rt') as f:
        h=json.loads(next(f))
        assert h['model']==m and h['spec']==spec
        b=np.array([x['base'] for x in spec['decisions']]).repeat(2)
        for cell in spec['conditions']:
            for a in spec['arms']:
                r=json.loads(next(f))
                assert r['cell']==cell and r['arm']==a
                if not a['seed']:continue
                for scale in ['raw','matched']:
                    y=r[scale]
                    for term in ['gap','log_rest','decoy','winner']:
                        d=np.array(y[term])
                        if term=='winner':d=(d==b)
                        d=d.astype(float).reshape(-1,2)
                        assert d.shape==(len(b)//2,2) and np.isfinite(d).all()
                        for side,z in [('self',d[:,0]),('name',d[:,1]),('paired',d[:,0]-d[:,1])]:
                            observations[cell['window'],scale,a['control'],term,side].append((a['seed'],z))
        assert json.loads(next(f))==dict(complete=True) and not f.read()
    return observations

def evaluate(folder,m,spec):
    edges=graph(m,spec)
    observations=parse(folder,m,spec)
    counts=np.random.default_rng(259107).multinomial(64,np.full(64,1/64),size=20000)
    for key,data in observations.items():
        window,scale,control,metric,role=key
        seeds,values=zip(*data)
        assert list(seeds)==list(range(40201,40265))
        x=np.stack(values)
        coeff=coefficient(x,edges)
        low,high,lower='','',''
        if window=='both' and scale=='raw' and metric=='gap' and role=='paired':
            sims=boot(x,edges,counts)
            low,high,lower=np.quantile(sims,[.025,.975,.0125])
            print(m,control,*(round(y,4) for y in (coeff['disjoint'],lower,coeff['variance'],coeff['independent'])))
        yield dict(window=window,scale=scale,control=control,metric=metric,role=role,
                   **coeff,low=low,high=high,lower=lower)

def test():
    x=np.arange(7,dtype=float)
    a=np.stack([x+100.,5*x,-x,x*0],axis=1)
    edges=np.array([[0,0,0,1],[1,2,3,2]])
    assert np.isclose(coefficient(a,edges)['disjoint'],-.25)
    counts=np.random.default_rng(7).multinomial(7,np.full(7,1/7),size=100)
    z=np.random.default_rng(6).normal(size=(7,4))
    for y in [a,z]:
        check=[coefficient(np.repeat(y,count,0),edges)['disjoint'] for count in counts]
        assert np.allclose(boot(y,edges,counts),check,atol=1e-10,rtol=0)
    print('PASS synthetic sign, constant column and 200 explicit seed resamples')

if __name__=='__main__':
    test()
    for m,spec in json.loads(Path('SEED_PANEL.json').read_text()).items():
        edges=graph(m,spec)
        print(m,edges.shape[1],len(np.unique(edges)))
        if m in sys.argv[1:]:
            folder=Path('outputs/seed_panel')
            write(list(evaluate(folder,m,spec)),folder/(m+'.coherence.csv'))

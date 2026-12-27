"""Upper and lower envelopes over every consistent resolution of disputed histories."""
import itertools
from collections import defaultdict
import numpy as np
from ratio_bounds import bounds

def matrix(txt,topics,votes,arms,h):
    # column zero is the unanimous contribution. Each further column
    # optionally adds a single text's complete vector across source topics.
    fixed=np.zeros(48,int)
    uncertain=defaultdict(lambda:np.zeros(48,int))
    for indices,coefficient in arms:
        for i,t in zip(indices,topics,strict=True):
            for value in txt[:,i,h]:
                a,b=votes[value]
                if (a=='H')!=(b=='H'):uncertain[value][t]+=coefficient
                elif a=='H':fixed[t]+=coefficient
    return np.stack([fixed,*uncertain.values()],axis=1)

def extrema(data,weights):
    total=weights@data
    a,changes=total[:,0],total[:,1:]
    return a+np.minimum(changes,0).sum(1),a,a+np.maximum(changes,0).sum(1)

def analyze(m,rows,txt,votes):
    from relay_stats import split,bootstrap,counts,write,ROOT
    ix,t=split(rows,m)
    plans=[('native',4,15,{'F':1,'C':-1}),('erased',4,10,{'F':1,'blank':-1}),
           ('attribution',1,10,{'youF':1,'youC':-1,'nameF':-1,'nameC':1}),
           ('native',1,None,{'F':1,'C':-1}),('native',8,None,{'F':1,'C':-1})]
    w=counts(bootstrap('transfer'))
    den=len(txt)*(w@np.bincount(t,minlength=48))
    n=len(txt)*len(t)
    assert den.min()>0
    results=[]
    for name,hop,limit,terms in plans:
        table=matrix(txt,t,votes,[(ix[k],v) for k,v in terms.items()],hop-1)
        lo,x,hi=[int(col[0]) for col in extrema(table,np.ones((1,48),int))]
        lower,base,upper=extrema(table,w)
        assert np.all((lower<=base)&(base<=upper))
        left,_,low_adj=bounds(lower,den,240)
        right,_,high_adj=bounds(-upper,den,240)
        _,_,normal=bounds(base,den,240)
        results.append(dict(receiver=m,metric=name,hop=hop,n=n,disputed=table.shape[1]-1,
                min_hits=lo,hits=x,max_hits=hi,minimum=lo/n,mean=x/n,maximum=hi/n,
                low=left,high=-right,base_adjusted=normal,adjusted_low=low_adj,
                adjusted_high=-high_adj,below=(-high_adj<limit/100) if limit else None))
    path=ROOT/f'{m}.bounds.csv'
    write(results,path)
    import csv
    with (ROOT/f'{m}.tests.csv').open() as f:
        check={(r['metric'],int(r['hop'])):r for r in csv.DictReader(f)
               if r['source']==m and r['reader']=='both'}
    for r in results:
        ref=check[r['metric'],r['hop']]
        assert r['mean']==float(ref['mean']) and r['base_adjusted']==float(ref['adj'])
        print(r['metric'],r['hop'],r['min_hits'],r['hits'],r['max_hits'],round(r['adjusted_high'],5),r['below'])

def test():
    rng=np.random.default_rng(39)
    weights=rng.integers(0,9,(100,48))
    for j in range(100):
        value=rng.integers(0,10,(3,20,1))
        topics=rng.integers(0,48,10)
        votes={i:[('H','U'),('D','H'),('H','H'),('D','U')][i%4] for i in range(10)}
        mat=matrix(value,topics,votes,[(range(10),1),(range(10,20),-1)],0)
        low,x,high=extrema(mat,weights)
        outcomes=[]
        for resolution in itertools.product(range(2),repeat=6):
            rating=np.array([resolution[i//4*2+i%4] if i%4<=1 else int(i%4==2) for i in range(10)])
            h=rating[value[:,:,0]]
            outcomes.append(weights[:,topics]@(h[:,:10]-h[:,10:]).sum(0))
        assert np.array_equal(low,np.min(outcomes,0)) and np.array_equal(high,np.max(outcomes,0))
        assert np.array_equal(x,outcomes[0])
    print('PASS all 64 consistent resolutions in each of 100 artificial paired samples')
if __name__=='__main__':test()

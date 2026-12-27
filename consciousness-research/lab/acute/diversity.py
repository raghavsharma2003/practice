"""Split paired disagreement into between-role and within-role components."""
import itertools,sys
from pathlib import Path
import numpy as np
from twostories_stats import packet,codes,shuffle,evidence,tokenizer,draws,counts,LEVEL,lower,write

def split(feature,d):
    i,j=np.triu_indices(3,1)
    assert feature.shape==d.shape and len(d)==3 and np.max(abs(d))<=1
    same=feature[i]==feature[j]
    D=1-same.mean(0)
    B=(same*d[i]*d[j]).mean(0)
    W=D-B
    S=1-(same*(1+d[i])*(1+d[j])).mean(0)
    N=1-(same*(1-d[i])*(1-d[j])).mean(0)
    np.testing.assert_allclose((S+N)/2,W,atol=1.e-12)
    assert B.min()>=-1/3-1.e-12 and B.max()<=1 and abs(W).max()<=1+1.e-12
    return np.stack([D,W,B,S,N],1)

def terms(y,feature,keys,w):
    assert y.shape==(11,384,5)
    for k,(group,seed) in enumerate(keys):
        x=(y[k]-y[0])*[1,1,-1,1,1]
        sample=w@x.reshape(12,32,5).mean(1)/12
        low,hi,adj=np.quantile(sample,[.025,.975,LEVEL],axis=0)
        for j,name in enumerate(['total','within','between','self','named']):
            width=[1 if feature=='token' else 2/3,2,4/3,4,4][j]
            mc=lower(x[:,j]/width,LEVEL)*width
            yield dict(group=group,seed=seed,feature=feature,metric=name,
                       estimate=y[k,:,j].mean(),direction='loss' if j==2 else 'increase',
                       effect=x[:,j].mean(),lo=low[j],hi=hi[j],topic=adj[j],simulation=mc,
                       test=feature=='both' and k==1 and j<3,
                       passed=x[:,j].mean()>=.025 and min(mc,adj[j])>0)

def results(m):
    data,x,keys=packet(m)
    votes=codes(shuffle(data,m),Path('review/twostories')/m)
    ids=x['ids']
    end=np.isin(ids,tokenizer(m,1).all_special_ids)
    d=np.tanh(evidence(x['lp'],end)*.5)
    h=np.array([[votes[v] for v in row['lines']] for row in data]).reshape(*d.shape,2)=='H'
    w=counts(draws())
    for feature,g in [('both',h.all(-1)),('one',h[...,0]),('two',h[...,1]),('token',ids[...,0])]:
        y=np.stack([split(u,v) for u,v in zip(g,d,strict=True)])
        yield from terms(y,feature,keys,w)

def test():
    rng=np.random.default_rng(1212)
    for c in itertools.product(range(3),repeat=3):
        ix=np.array(list(itertools.product(range(3),repeat=3))).T
        for p,q in [np.array([[0,0,1],[.25,.75,0]]),rng.dirichlet([1]*3,size=2)]:
            labels=np.eye(3)[list(c)]
            s,n=p@labels,q@labels
            a,b=1-s@s,1-n@n
            weight=((p+q)[ix]/2).prod(0)
            z=split(np.array(c)[ix],((p-q)/(p+q))[ix])
            np.testing.assert_allclose(weight@z,[1-((s+n)**2).sum()/4,(a+b)/2,((s-n)**2).sum()/4,a,b],
                                       atol=1.e-12,rtol=0)
    print('PASS every grouping of three messages, disjoint and overlapping role laws')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':
            test()
            continue
        rows=list(results(m))
        write(rows,Path('outputs/channel')/(m+'.diversity.csv'))
        for r in rows:
            if r['group'] in ['clean','lag_1'] and r['feature'] in ['both','token'] and r['metric'] in ['total','within','between']:
                print(m,r['feature'],r['group'],r['metric'],
                      *(round(r[k],5) for k in ('estimate','effect','lo','hi','topic','simulation')))

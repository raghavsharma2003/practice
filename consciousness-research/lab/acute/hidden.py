"""Lower estimates of the information lost when compressing a message to its ratings."""
from pathlib import Path
import sys,itertools
import numpy as np
from twostories_stats import packet,codes,shuffle,evidence,tokenizer,draws,counts,lower,write

LEVEL=.025/4

def entropy(x):
    assert x.min()>=0 and x.max()<=1
    def term(z):
        return -z*np.log2(z,where=z>0,out=np.zeros_like(z,dtype=float))
    return term(x)+term(1-x)

def estimate(p,cells,include=None):
    assert p.shape==cells.shape and len(p)==3
    same=cells[:,None]==cells[None,:]
    mean=(same*p[None,:]).sum(1)/same.sum(1)
    z=entropy(mean)-entropy(p)
    if include is not None:
        assert (same<=(include[:,None]==include[None,:])).all()
        z*=include
    v=z.mean(0)
    # Individual contributions can be negative, the mean for each cell cannot.
    assert v.min()>=-1.e-12 and v.max()<=1+1.e-12
    return v

def centered(d,h):
    i,j=np.triu_indices(3,1)
    w=(2*h-1)*d
    u=.5*(w[i]*w[j]).mean(0)
    b=((h[i]==h[j])*d[i]*d[j]).mean(0)
    np.testing.assert_allclose(b-.5*(d[i]*d[j]).mean(0),u,atol=1.e-12,rtol=0)
    assert u.min()>=-1/6-1.e-12 and u.max()<=.5+1.e-12
    return b,u

def groups(labels,ids):
    a,b=np.moveaxis(labels,-1,0)
    h=(a==2)&(b==2)
    pair=a+4*b
    return h,dict(votes=pair,votes_token=pair+16*ids,binary=h,first=a,second=b,history=h)

def results(m):
    data,x,keys=packet(m)
    votes=codes(shuffle(data,m),Path('review/twostories')/m)
    ids=x['ids']
    stop=np.isin(ids,tokenizer(m,1).all_special_ids)
    d=np.tanh(evidence(x['lp'],stop)*.5)
    w=counts(draws())
    for k,(group,seed) in enumerate(keys):
        labels=np.array([['ADHU'.index(a) for a in votes[v]] for v in data[k]['lines']])
        h,features=groups(labels.reshape(3,384,2),ids[k,:,:,0])
        old,new=centered(d[k],h)
        p=(d[k]+1)/2
        est={name:estimate(p,v,h if name=='history' else None) for name,v in features.items()}
        for a,b in [('binary','votes'),('votes','votes_token'),('votes','history'),
                    ('first','votes'),('second','votes')]:
            assert np.min(est[a]-est[b])>=-1.e-12
        for name,z in est.items():
            target={'votes':.05,'votes_token':.005}.get(name) if k==1 else None
            mc=(lower(2*z-1,LEVEL)+1)/2
            lo,hi,topic=np.quantile(w@z.reshape(12,32).mean(1)/12,[.025,.975,LEVEL])
            yield dict(group=group,seed=seed,summary=name,estimate=z.mean(),lo=lo,hi=hi,
                       topic=topic,simulation=mc,threshold=target,
                       passed=min(mc,topic)>=target if target else None,
                       B=old.mean(),centered_B=new.mean())

def test():
    ix=np.array(list(itertools.product(range(4),repeat=3))).T
    rng=np.random.default_rng(16352)
    for s,n in [np.array([[.1,.9,0.,0.],[0.,0.,.9,.1]]),*rng.dirichlet(np.ones(4),size=(20,2))]:
        m=(s+n)/2
        p=s/(s+n)
        wt=m[ix].prod(0)
        for a in itertools.product(range(2),repeat=4):
            g=np.array(a,dtype=bool)
            b,u=centered(2*p[ix]-1,g[ix])
            np.testing.assert_allclose([b@wt,u@wt],.5*((s-n)@g)**2,atol=1.e-12)
            for keep in [False,True]:
                exact=0.
                for flag in set(a):
                    if keep and not flag:continue
                    mask=g==flag
                    mean=m[mask]@p[mask]/m[mask].sum()
                    exact+=m[mask]@(entropy(mean)-entropy(p[mask]))
                value=estimate(p[ix],g[ix],g[ix] if keep else None)@wt
                assert -1.e-12<=value<=exact+1.e-12
        np.testing.assert_allclose(estimate(p[ix],ix),0.,atol=1.e-12)
    print('PASS all binary partitions of four messages, partial contributions and centered scores')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':
            test()
            continue
        a=list(results(m))
        write(a,Path('outputs/channel')/(m+'.hidden.csv'))
        for r in a:
            if r['group'] in ['clean','lag_1'] and r['summary'] in ['votes','votes_token','history']:
                print(m,r['group'],r['summary'],*(round(r[x],6) for x in ('estimate','topic','simulation','B','centered_B')))

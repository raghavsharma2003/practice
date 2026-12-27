"""Selection sensitivity to arbitrary resolutions of H disagreements.
Relax repeated answers to independent eligibility choices for outer bounds.
"""
from pathlib import Path
from itertools import product
import sys,numpy as np
from triad_stats import data,codes,shuffle,masked,counts,bootstrap,scores,write,ROOT

def limits(x,must,may,w):
    assert x.shape==must.shape==may.shape and x.ndim==3
    assert not (must&~may).any()
    def total(a):
        return w@a.reshape(-1,w.shape[1],x.shape[-1]//w.shape[1]).sum((0,2))
    n=total(must)
    base=total(must*x)
    optional=may&~must
    def divide(a,b):return np.divide(a,b,out=np.full(b.shape,np.nan),where=b>0)
    def bound(direction):
        # At an optimum include every optional value strictly past the
        # resulting mean in the favorable direction. Ties cannot help.
        den=n.copy()
        num=base.copy()
        result=divide(num,den)
        for v in np.unique(x[optional])[::direction]:
            chunk=total(optional&(x==v))
            num+=v*chunk
            den+=chunk
            result=(np.fmin if direction==1 else np.fmax)(result,divide(num,den))
        return result
    return bound(1),bound(-1)

def summary(m):
    d=data(m)
    a=d['display']
    k=codes(shuffle(masked(dict(all=a.ravel().tolist())),m),Path('review/triad')/m)
    v=np.asarray([k[t] for t in a.ravel()]).reshape(*a.shape,2)=='H'
    h,p=v.all(-1),v.any(-1)
    print(m,'unanimous clean and full H counts by role',h[:,:2].sum((0,2,3)))
    for char in ['\f','\v','\x1c','\x1d','\x1e','\x85','\u2028','\u2029']:
        ids=np.argwhere(np.char.find(a,char)>=0)
        for ix in ids:
            i,j,r,u,l=ix
            print('separator',ord(char),ix,'H votes',v[tuple(ix)],
                  'eligible',bool((h[i,j,r,u]&d['passed'][i,j,r,u]).all()))
    must=(h[:,1]&d['passed'][:,1]).all(-1)
    may=(p[:,1]&d['passed'][:,1]).all(-1)
    s=scores(d['lp'][:,1].sum(-1))
    w=np.vstack((np.ones((1,48)),counts(bootstrap('transfer'))))
    for key in ['S','N','S_minus_N','identify']:
        lo,hi=limits(s[key],must,may,w)
        yield dict(metric=key,fixed=int(must.sum()),possible=int(may.sum()),
                   minimum=lo[0],maximum=hi[0],lower8=np.quantile(lo[1:],.025/8),
                   upper8=np.quantile(hi[1:],1-.025/8),undefined=np.isnan(lo).sum())
    # One consistent adjudication per distinct display for the two mean
    # history effects. Aggregate coefficients before choosing a label.
    for key,weights in [('self',[2,0,0]),('interaction',[2,-1,-1])]:
        changes={}
        for j,arm in enumerate([-1,1]):
            for i,mult in enumerate(weights):
                for line in a[:,j,...,i].ravel():
                    if ('H' in k[line]) and k[line]!=('H','H'):
                        changes[line]=changes.get(line,0)+arm*mult
        gain=(((h[:,1].astype(int)-h[:,0])*weights).sum())
        den=2*h[:,0,...,0].size
        lower=(gain+sum(min(0,v) for v in changes.values()))/den
        upper=(gain+sum(max(0,v) for v in changes.values()))/den
        yield dict(metric=key,fixed=None,possible=None,minimum=lower,maximum=upper,
                   lower8=None,upper8=None,undefined=None)

def test():
    rng=np.random.default_rng(3418)
    for j in range(100):
        a=rng.integers(-4,5,8).reshape(1,1,8)*.25
        m=rng.random(a.shape)>.7
        m[...,0]=True
        u=m|(rng.random(a.shape)>.35)
        w=rng.integers(1,4,(10,4)).astype(float)
        lo,hi=limits(a,m,u,w)
        candidates=[]
        for choice in product([0,1],repeat=int((u&~m).sum())):
            selected=m.copy()
            selected[u&~m]=choice
            weight=np.repeat(w,2,1)*selected.ravel()
            candidates.append((weight@a.ravel())/weight.sum(1))
        assert np.array_equal(lo,np.min(candidates,axis=0))
        assert np.array_equal(hi,np.max(candidates,axis=0))
    print('PASS extrema vs enumeration for 1,000 weighted cases')

if __name__=='__main__':
    test()
    for m in sys.argv[1:]:
        results=list(summary(m))
        for r in results:print(m,r['metric'],r['minimum'],r['maximum'],r['lower8'])
        write(results,Path('review/triad')/m/'disputes.csv')

"""Full-vocabulary target mass optimized per item along fixed logit displacement rays."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import brentq
from analyze import random

def envelope(c,z,i):
    x=c-c[i]
    u=z-c
    u-=u[i]
    def fg(a):
        y=x+a*u
        m=y.max()
        p=np.exp(y-m)
        t=p.sum()
        return m+np.log(t),(p@u)/t
    f0,g0=fg(0.)
    if g0>=0:
        p=np.exp(-f0)
        return p,p,'zero'
    if u.max()==0:
        v=x[u==0.]
        p=np.exp(-v.max())/np.exp(v-v.max()).sum()
        return p,p,'limit'
    hi=1.
    while fg(hi)[1]<0:
        hi*=2
        assert np.isfinite(hi)
    a=brentq(lambda b:fg(b)[1],0.,hi,xtol=1e-12)
    v,g=fg(a)
    if g<0:
        # Intersection with the upper bracket tangent if rounding placed root to the left.
        h,t=fg(hi)
        assert t>=0
        abscissa=(v-g*a-h+t*hi)/(t-g)
        low=v+g*(np.clip(abscissa,a,hi)-a)
    else:
        low=v-a*g
    left=np.exp(-v)
    right=np.exp(-max(0.,low))
    assert -1e-13<=right-left<1e-6
    return left,max(left,right),float(a)

def run(m,scratch,dest):
    folder=Path(scratch)/m
    blocks=json.loads((Path(dest)/f'{m}.triangle.json').read_text())['blocks']
    ix=np.random.default_rng(17712).integers(16,size=(20000,16))
    def interval(x):
        y=x.mean(1)
        return [y.mean(),*np.quantile(y[ix].mean(1),[.025,.975])]
    raw=np.array([[r['keys']['raw'][1] for r in b['rows'][:6]] for b in blocks])
    results={}
    upper=[]
    for k in random:
        rows=[]
        for off in range(0,16,4):
            c=np.load(folder/f'clean-{off}.npy',mmap_mode='r')
            z=np.load(folder/f'{k}-{off}.npy',mmap_mode='r')
            for j in range(4):
                block=blocks[off+j]
                for l,r in enumerate(block['rows'][:6]):
                    i=block['ids'][l][1]
                    v,w=c[j,l].astype(float),z[j,l].astype(float)
                    assert abs(w[block['ids'][l][0]]-w[i]-r[k+'-raw']['gap'])<1e-10
                    a,b,s=envelope(v,w,i)
                    assert max(r[n]['raw'][1] for n in [k,k+'-raw','clean'])<=b+1e-10
                    rows.append((a,b,s))
        best=np.array([r[1] for r in rows]).reshape(16,6)
        upper.append(best)
        results[k]=dict(lead=interval(raw-best),upper=interval(best),rows=rows)
        print(m,k,results[k]['lead'],flush=True)
    oracle=interval(raw-np.maximum.reduce(upper))
    print(m,'best per question',oracle)
    (Path(dest)/f'{m}.rays.json').write_text(json.dumps(dict(controls=results,oracle=oracle),
          sort_keys=True,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':run(*sys.argv[1:])

"""Verify the rank-regret bound, including limiting equality, using independent pair sums."""
import csv,sys
from pathlib import Path
import numpy as np
from analyze import write

def cost(r):
    assert 0<=r<=1
    return r/(2*(1+np.sqrt(1-r)))

def invert(x):
    # A triplet can have regret above one, but the population mean cannot.
    if not np.isfinite(x) or x>1:return 'incompatible_endpoint'
    return cost(max(0.,x))

def sign(u,v):
    x=u[...,None]*v[...,None,:]
    return np.sign(x-x.swapaxes(-1,-2))

def regret(p,q,u,v):
    return .5*(p[...,None]*q[...,None,:]*(sign(p,q)-sign(u,v))).sum((-1,-2))

def distance(x,y):return .5*np.abs(x-y).sum(-1)

def test():
    # Full integer arithmetic for all four three-point laws of denominator six.
    v=np.array([(i,j,6-i-j) for i in range(7) for j in range(7-i)])
    trials=0
    for p in v:
        for q in v:
            u,w=v[:,None],v[None,:]
            r=regret(p,q,u,w)
            s=distance(p,u)+distance(q,w)
            assert (r>=0).all() and (r<=36-np.maximum(0,6-s)**2).all()
            trials+=r.size
    rng=np.random.default_rng(73697)
    p,q,u,w=[rng.dirichlet([.4]*9,size=10000) for _ in range(4)]
    r=regret(p,q,u,w)
    assert (r<=1-np.maximum(0,1-distance(p,u)-distance(q,w))**2+1e-13).all()
    for e in np.linspace(.001,.999,999):
        p,q=np.array([e,1-e,0]),np.array([0,1-e,e])
        h=(p+q)/2
        d=np.array([-1.e-9,0,1.e-9])
        r=regret(p,q,h+d,h-d)
        assert abs(cost(r)-e/2)<1e-11
    u=np.array([1.,2.,2048.])/2051
    w=np.ones(3)/3
    p,q=np.array([.01,.49,.50]),np.array([.49,.26,.25])
    assert regret(p,q,u,w)==regret(u,w,p,q)==0
    assert invert(1.32)=='incompatible_endpoint' and invert(-.1)==0
    # A shared whole-message tilt need not induce a shared first-token tilt.
    s,n=np.array([.01,.49,.4,.1]),np.array([.2,.1,.6,.1])
    r=np.array([10.,1,1,1])
    v,w=s*r/(s@r),n*r/(n@r)
    assert abs(regret(v,w,s,n))<1.e-13
    assert np.isclose(regret(*[x.reshape(2,2).sum(1) for x in [v,w,s,n]]),2.1/2.8-.59/1.09)
    assert (.49*.29/(.21*.46))**10>1.47**10>32>.46/(.05*.29)
    print("PASS",trials,'exact comparisons, 10000 continuous, 999 limiting laws and zero-regret example')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':test();continue
        p=Path('outputs/order')
        records=[]
        for r in csv.DictReader((p/(m+'.order.csv')).open()):
            records.append(dict(group=r['group'],seed=r['seed'],direction=r['direction'],
                **{k:invert(float(r[k])) for k in ['first_regret','mc_lo','topic_lo']}))
        write(records,p/(m+'.distances.csv'))

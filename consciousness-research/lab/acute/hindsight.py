"""Exact best sign of a homogeneous linear combination of three assignment margins."""
from collections import Counter
from fractions import Fraction
from itertools import product
import math,sys

def dot(u,v):return u[0]*v[0]+u[1]*v[1]+u[2]*v[2]

def primitive(v):
    d=math.gcd(*v) or 1
    return tuple(x//d for x in v)

def convert(values):
    ratios=[float(y).as_integer_ratio() for y in values]
    denom=max(d for _,d in ratios)
    return primitive([n*(denom//d) for n,d in ratios])

def score(w,rows):
    a=Counter((v>0)-(v<0) for v in map(lambda r:dot(r,w),rows))
    return 2*a[1]+a[0]

def on_plane(p,rows):
    # Coordinates in a rational basis perpendicular to p.
    k=next(i for i in range(3) if p[i])
    i,j=(k+1)%3,(k+2)%3
    plus=minus=before=0
    events={}
    for r in rows:
        a=p[k]*r[i]-p[i]*r[k]
        b=p[k]*r[j]-p[j]*r[k]
        if not (a or b):
            plus+=dot(r,p)>0
            minus+=dot(r,p)<0
            continue
        # Score at angle 0 minus epsilon. The first half-turn flips every sign.
        positive=a>0 or (a==0 and b<0)
        before+=positive
        step=-1 if positive else 1
        ray=primitive((step*b,-step*a))
        events[ray]=events.get(ray,0)+step
    side=1 if plus>=minus else -1
    bonus=max(plus,minus)
    if not events:return bonus,tuple(side*b for b in p)
    # Fast tentative order. Verify each neighbor by exact determinants.
    rays=sorted(events,key=lambda v:math.atan2(v[1],v[0]))
    if any(a*d<=b*c for (a,b),(c,d) in zip(rays,rays[1:])):
        rays.sort(key=lambda v:(1,Fraction(-v[0],v[1])) if v[1] else (0,0))
        assert all(a*d>b*c for (a,b),(c,d) in zip(rays,rays[1:]))
    n=len(rows)-plus-minus
    best=-1
    live=before
    for z,v in enumerate(rays):
        live+=events[v]
        if max(live,n-live)>best:
            best=max(live,n-live)
            q=z
            orient=1 if live>=n-live else -1
    assert live+before==n
    # Interior direction just after the chosen ray, then a small tilt to the better side.
    a,b=rays[q]
    if len(rays)==1:c,d=-b,a
    else:
        c,d=rays[q+1] if q+1<len(rays) else tuple(-v for v in rays[0])
    x,y=orient*(a+c),orient*(b+d)
    w=[0]*3
    w[i],w[j],w[k]=x*p[k],y*p[k],-x*p[i]-y*p[j]
    scale=max(abs(dot(p,r)) for r in rows)+1
    return bonus+best,primitive([z*scale+side*u for z,u in zip(w,p)])

def oracle(rows):
    vectors=[primitive([int(t) for t in row]) for row in rows]
    assert all(tuple(x)==tuple(int(t) for t in x) and len(x)==3 for x in rows)
    nonzero=[r for r in vectors if any(r)]
    extra=len(vectors)-len(nonzero)
    if not nonzero:return extra,(0,0,0)
    record=-1
    planes=sorted({max(r,tuple(-t for t in r)) for r in nonzero})
    for p in planes:
        hits,w=on_plane(p,nonzero)
        if hits>record:
            assert score(w,nonzero)==2*hits
            record,winner=hits,w
            if record==len(nonzero):break
    return extra+2*record,winner

def test():
    import random
    rng=random.Random(1231)
    assert oracle([(0,0,0)]*10)[0]==10
    assert oracle([(-1,1,2),(2,-2,-4),(0,0,0)])[0]==3
    assert oracle([(0,1,0),(1,1,0),(0,-2,0),(0,0,0)])[0]==5
    t=2**80
    assert oracle([(t,1,0),(-t-1,-1,0),(0,0,1)])[0]==6
    assert convert([.5,.25,-.125])==(4,2,-1)
    assert convert([.5,.5+2**-53,0])==(2**52,2**52+1,0)
    # Small coordinates make exhaustive witness search feasible.
    universe=list(product(range(-1,2),repeat=3))
    weights=list(product(range(-6,7),repeat=3))
    for _ in range(60):
        rows=rng.choices(universe,k=rng.randrange(1,24))
        best,w=oracle(rows)
        assert score(w,rows)==best and best==max(score(x,rows) for x in weights)
    print('PASS reversal, ties, parallel planes, extremely narrow cell and 60 exact grid comparisons')

if __name__=='__main__':test()

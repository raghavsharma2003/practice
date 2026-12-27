"""Order-only preservation versus erasure in the frozen external feedback graph."""
from collections import Counter
from itertools import permutations
from functools import lru_cache
from recurrence_graph import reach,MERGED,UNKNOWN

@lru_cache(None)
def excursions(q):
    x,y=[r for r in range(3) if r!=q]
    return tuple(tuple((x,y)[(i+d)%2] for i in range(n))+(q,)
                 for n in range(1,8) for d in (0,1))

def advance(g,s,word):
    for k in word:
        if s<0:break
        s=g.edges[s,k]
    return s

def radii(g):
    """Distance to the first possible erasure, then worst such distance over successors."""
    d={MERGED:0}
    for depth in range(1,len(g.nodes)+1):
        more={s:depth for (s,_),t in g.edges.items() if s not in d and t in d}
        if not more:break
        d.update(more)
    out={}
    for root in range(len(g.nodes)):
        visited=reach(g.edges,root)
        out[root]=max(d[s] for s in visited) if all(s in d for s in visited) else None
    return out

def words(q,a,b):
    keep=(q,)+a+b+(a[0],)
    erase=(q,)+b+a+(a[0],)
    assert keep!=erase and keep[-2:]==erase[-2:]
    def edges(x):
        z=Counter(zip(x,x[1:]))
        assert all(i!=j for i,j in z)
        return z
    assert edges(keep)==edges(erase) and Counter(keep)==Counter(erase)
    return keep,erase

def options(g):
    paths=reach(g.edges,g.begin)
    lengths=radii(g)
    for s,(q,c,f) in enumerate(g.nodes):
        prefix=tuple(k for _,k in paths[s])
        assert advance(g,g.begin,prefix)==s
        runs=excursions(q)
        once={a:advance(g,s,a) for a in runs}
        for a,b in permutations(runs,2):
            if once[a]<0 or advance(g,once[a],b)!=s:continue
            if advance(g,once[b],a)!=MERGED:continue
            words(q,a,b)
            yield s,prefix,a,b,lengths[s]

FIELDS='order forward reverse weak equal fragile vote0 vote1 no_copy equal_order fragile_order'.split()
def find(g,votes):
    winners={}
    n=0
    for s,prefix,a,b,length in options(g):
        n+=1
        pair=g.answers[s,a[0]]
        c,f=[tuple(votes[t]) for t in pair]
        def pos(x,y):return set(x)<=set('AD') and set(y)=={'H'}
        forward=pos(c,f)
        copy=[bool(t) and v.startswith(t) for t,v in zip(g.nodes[s][1:],pair,strict=True)]
        checks=dict(order=True,forward=forward,reverse=pos(f,c),
                    weak=f==('H','H') and c!=('H','H'),
                    equal=forward and len(a)==len(b),fragile=forward and length is not None,
                    vote0=pos(c[0],f[0]),vote1=pos(c[1],f[1]),no_copy=forward and not any(copy),
                    equal_order=len(a)==len(b),fragile_order=length is not None)
        assert set(checks)==set(FIELDS)
        rank=(len(prefix)+len(a)+len(b),prefix,a,b,s)
        for key,take in checks.items():
            if not take or (key in winners and winners[key][0]<=rank):continue
            out=dict(state=s,reach=(0,)+prefix,A=a,B=b,probe=a[0],radius=length,
                     memory=g.nodes[s],answers=pair,votes=[c,f],copy=copy,truncated=g.truncated[s,a[0]])
            winners[key]=rank,out
    metrics={k:int(k in winners) for k in FIELDS}
    metrics['open']=int(UNKNOWN in g.edges.values())
    metrics['net']=metrics['forward']-metrics['reverse']
    metrics['worst_net']=metrics['forward']-max(metrics['reverse'],metrics['open'])
    # Store the shortest certificates separately. Identical witnesses share a record.
    catalog={}
    for k,(rank,item) in winners.items():
        catalog.setdefault(rank,dict(**item,certifies=[]))['certifies'].append(k)
    return metrics,dict(scripts=n,witnesses=list(catalog.values()))

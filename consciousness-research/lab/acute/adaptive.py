"""Maximum survival under a conditional probability floor on both choices."""
from collections import deque
from recurrence_graph import MERGED,UNKNOWN

HORIZONS=(8,16,32,64,128)
DENOMS=(1,16,8,4,2)  # 1 encodes zero floor

def values(begin,edges,denoms=DENOMS,horizons=HORIZONS):
    n=len(edges)//2
    buckets=[[] for _ in range(n)]
    for (s,_),j in edges.items():
        assert 0<=s<n and UNKNOWN<=j<n
        buckets[s].append(j)
    assert begin==MERGED or 0<=begin<n
    assert all(len(row)==2 for row in buckets)
    assert (UNKNOWN,MERGED)==(-2,-1)
    out={}
    # The last two array elements are an observed unequal frontier and merger.
    for d in denoms:
        hi=lo=[1]*(n+1)+[0]
        scale=1
        for t in range(1,max(horizons)+1):
            scale*=d
            def update(v,frontier):
                q=[]
                for i,j in buckets:
                    x,y=v[i],v[j]
                    if x<y:x,y=y,x
                    q.append((d-1)*x+y if d>1 else x)
                return q+[frontier,0]
            lo,hi=update(lo,0),update(hi,scale)
            if t in horizons:
                a,b=lo[begin],hi[begin]
                assert 0<=a<=b<=scale
                out[d,t]=(a,b)
    return out

def further(g,known):
    """Expand an unequal target only if both paired exits have been observed."""
    bank=g.origin['bank']
    def row(u):
        a,c,f=u
        ans={}
        for b in range(3):
            if a==b:continue
            i,j=((bank[a],x,bank[b]) for x in (c,f))
            if i not in known or j not in known:return None
            v,w=known[i],known[j]
            ans[b]=(b,v,w) if v!=w else None
        return ans
    ix=dict(g.ids)
    size=len(ix)
    todo=deque(g.nodes)
    edges={}
    while todo:
        u=todo.popleft()
        i=ix[u]
        for b,v in row(u).items():
            if v is None:j=MERGED
            else:
                if v not in ix:
                    if row(v) is None:ix[v]=UNKNOWN
                    else:
                        ix[v]=size
                        size+=1
                        todo.append(v)
                j=ix[v]
            e=i,b
            if e in g.edges:
                assert g.edges[e]==j or g.edges[e]==UNKNOWN and (j==UNKNOWN or j>=len(g.nodes))
            assert e not in edges
            edges[e]=j
    assert g.edges.keys()<=edges.keys() and len(edges)==size*2
    return edges

def compare(g,known,check=None,**kw):
    extra=further(g,known)
    def solve(edges):
        r=values(g.begin,edges,**kw)
        if check:assert r==check(g.begin,edges)
        return r
    a=solve(g.edges)
    b=solve(extra) if extra!=g.edges else a
    for key,(lo,hi) in a.items():assert lo<=b[key][0]<=b[key][1]<=hi
    return a,b,len(extra)//2

def passes(prob,d=4,t=64):return prob*100<=d**t

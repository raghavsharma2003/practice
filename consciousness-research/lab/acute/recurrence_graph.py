"""Exact extrema over reachable recurrent paths of a finite two-choice graph."""
from collections import deque
from fractions import Fraction
import random

MERGED=-1
UNKNOWN=-2

def reach(edges,start):
    # Each edge has the key (source vertex, next question).
    adj={}
    for e in edges:adj.setdefault(e[0],[]).append(e)
    paths={start:()}
    queue=deque([start])
    while queue:
        i=queue.popleft()
        for e in adj.get(i,[]):
            if edges[e] not in paths:
                paths[edges[e]]=paths[i]+(e,)
                queue.append(edges[e])
    return paths

def recurrent(edges):
    vertices=set(i for i,k in edges)
    after={v:set(reach(edges,v)) for v in vertices}
    return {e for e,j in edges.items() if j in vertices and e[0] in after[j]}

def optimum(weights,edges,sign):
    # Exact integer weights. Among walks of each length ending at each vertex,
    # retain a best one. A simple cycle visits at most n vertices. Closed walks
    # attaining a larger mean than every simple cycle are impossible.
    vertices=sorted(set(i for i,k in weights))
    adj={i:[] for i in vertices}
    for e,w in weights.items():
        assert w in (-1,0,1) and edges[e] in adj
        adj[e[0]].append((e,int(w)*sign))
    best=None
    for root in vertices:
        active={root:(0,())}
        for size in range(1,len(vertices)+1):
            later={}
            for here,(v,run) in active.items():
                for e,w in adj[here]:
                    j=edges[e]
                    if j not in later or v+w>later[j][0]:
                        later[j]=(v+w,run+(e,))
            active=later
            if root in active:
                v,run=active[root]
                rate=Fraction(v,size)
                if best is None or rate>best[0]:best=rate,run
    if best is None:return None,()
    rate,run=best
    assert len(set(run))==len(run)
    assert all(edges[a]==b[0] for a,b in zip(run,run[1:]+run[:1],strict=True))
    assert sign*rate==Fraction(sum(int(weights[e]) for e in run),len(run))
    return sign*rate,run

def solve(start,edges,weights):
    """start is after hop one. Paths count subsequent choices only."""
    assert start in (MERGED,0)
    paths=reach(edges,start)
    states={i for i in paths if i>=0}
    assert states=={i for i,k in edges}
    assert len(edges)==2*len(states)
    assert all(sum(i==v for i,k in edges)==2 for v in states)
    assert set(weights)==recurrent(edges)
    assert set(paths)<=states|{MERGED,UNKNOWN}
    open_graph=UNKNOWN in paths
    merges=MERGED in paths
    hi,p=optimum(weights,edges,1)
    lo,q=optimum(weights,edges,-1)
    can=hi is not None and 2*hi>=1
    reverse=lo is not None and 2*lo<=-1
    # A repeatable divergent trajectory witnesses avoidance. A finite prefix
    # that only exhausts the allowance is not such a trajectory.
    every=not merges and not open_graph and lo is not None and 2*lo>=1
    forced=not open_graph and not weights
    def route(run):
        if not run:return None
        return dict(before=paths[run[0][0]],repeat=run)
    last=None
    if forced:
        assert merges
        def delay(v,cache):
            if v==MERGED:return 0
            if v not in cache:cache[v]=1+max(delay(j,cache) for (i,k),j in edges.items() if i==v)
            return cache[v]
        last=1+delay(start,{})
    return dict(expanded=len(states),unresolved=open_graph,cyclic_edges=len(weights),
                avoid=bool(weights),merge=merges,first_merge=(1+len(paths[MERGED]) if merges else None),
                forced=forced,last_merge=last,forward=can,reverse=reverse,net=int(can)-int(reverse or open_graph),
                universal=every,possible_forward=can or open_graph,possible_reverse=reverse or open_graph,
                high=str(hi) if p else None,low=str(lo) if q else None,
                up=route(p),down=route(q),erase=paths.get(MERGED),frontier=paths.get(UNKNOWN))

def test():
    assert solve(MERGED,{},dict())['last_merge']==1
    small={(0,1):1,(0,2):MERGED,(1,0):0,(1,2):MERGED}
    v=solve(0,small,{(0,1):1,(1,0):0})
    assert v['forward'] and v['high']=='1/2' and not v['reverse'] and v['first_merge']==2
    assert v['avoid'] and not v['universal'] and not v['forced']
    small[0,2]=UNKNOWN
    assert solve(0,small,{(0,1):1,(1,0):0})['net']==0
    small[1,0]=MERGED
    assert solve(0,small,{})['last_merge'] is None
    small[0,2]=MERGED
    assert solve(0,small,{})['last_merge']==3
    # Four-step return via a swapped pair. Swapping after step two
    # sustains text separation but the second half cancels the first.
    swapped={(i,1-i%2):(i+1)%4 for i in range(4)}
    swapped.update({(i,2):MERGED for i in range(4)})
    v=solve(0,swapped,{(i,1-i%2):1 if i<2 else -1 for i in range(4)})
    assert v['avoid'] and v['high']==v['low']=='0' and not v['forward'] and not v['reverse']
    # Exhaust simple cycles independently in random tiny graphs. Retain parallel edges.
    rng=random.Random(79845)
    for n in range(1,8):
        for _ in range(100):
            edges={(i,k):rng.randrange(-2,n) for i in range(n) for k in (0,1)}
            weights={e:rng.choice([-1,0,1]) for e in edges}
            found=set()
            def visit(v,walk,seen):
                for k in (0,1):
                    e=(v,k)
                    j=edges[e]
                    if j==home:
                        r=walk+(e,)
                        found.update(r)
                        yield Fraction(sum(weights[t] for t in r),len(r))
                    elif j>=0 and j not in seen:yield from visit(j,walk+(e,),seen|{j})
            allrates=[]
            for home in range(n):allrates+=list(visit(home,(),{home}))
            assert recurrent(edges)==found
            w={e:weights[e] for e in found}
            assert optimum(w,edges,1)[0]==max(allrates,default=None)
            assert optimum(w,edges,-1)[0]==min(allrates,default=None)
    print('PASS merged, unresolved, exactly half, last forced merger, and 700 exhaustive tiny graphs')

if __name__=='__main__':test()

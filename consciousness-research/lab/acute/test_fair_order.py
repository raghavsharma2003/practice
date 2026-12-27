"""Compare the blind flow method with solving time-to-absorption systems."""
from fair_order import exact,recurrent,reach,M
from review.recurrence.faircheck import check
import random

def test():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent/"review/recurrence"))
    from fairtest import cases
    for start,edges,w,expected in cases():
        result=exact(start,edges,w)
        assert all(result[k]==v for k,v in expected.items())
    check(M,{},{},exact(M,{},{}))
    rng=random.Random(361024)
    for n in range(1,41):
        for sample in range(25):
            # Last four draws per size have no merger or censoring.
            low=(-2 if sample<10 else -1 if sample<21 else 0)
            graph={(i,k):rng.randrange(low,n) for i in range(n) for k in (0,1)}
            seen=set(reach(graph,0))
            edges={e:j for e,j in graph.items() if e[0] in seen}
            w={e:rng.choice((-1,0,1)) for e in sorted(recurrent(edges))}
            check(0,edges,w,exact(0,edges,w))
    print('PASS flow crosscheck on 1000 random reachable subgraphs and initial equality')

if __name__=='__main__':test()

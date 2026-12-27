"""Cross-check order-only certificates against an independent enumerator."""
from types import SimpleNamespace
from random import Random
from itertools import product
from commute import find,advance,radii,words
from recurrence_graph import recurrent,MERGED,UNKNOWN
from review.recurrence.order_ref import audit

def build(qs,links):
    nodes=[(q,str(i)+'c',str(i)+'f') for i,q in enumerate(qs)]
    e={(i,k):links.get((i,k),MERGED) for i,q in enumerate(qs) for k in range(3) if q!=k}
    assert links.keys()<=e.keys()
    answers={k:[f"{v}c response {k}",f"{v}f response {k}"] for k,v in e.items()}
    return SimpleNamespace(nodes=nodes,edges=e,answers=answers,begin=0 if qs else MERGED,
                           truncated=dict.fromkeys(e,[True,True]))

def verify(g,votes):
    flags,data=find(g,votes)
    other=audit(g,votes)
    assert all(v==flags[k] for k,v in other.items())
    certificates=[]
    for r in data['witnesses']:
        s,p,a,b,k=(r[n] for n in ('state','reach','A','B','probe'))
        assert p[0]==0 and advance(g,g.begin,p[1:])==s and r['memory']==g.nodes[s]
        assert k==a[0] and r['answers']==g.answers[s,k]
        assert r['votes']==[tuple(votes[v]) for v in r['answers']]
        for n in range(3):
            start=p[1:]+(a+b)*n
            assert advance(g,g.begin,start+a+b)==s
            assert advance(g,g.begin,start+b+a)==MERGED
        words(p[-1],a,b)
        certificates.extend(r['certifies'])
    assert len(certificates)==len(set(certificates))
    assert set(certificates)=={k for k,v in flags.items() if v and k not in ('open','net','worst_net')}
    return flags

def test():
    verify(build([],{}),{})
    links={(0,1):1,(1,0):2,(2,2):3,(3,0):0}
    qs=[0,1,0,2]
    g=build(qs,links)
    assert radii(g)==dict.fromkeys(range(4),1)
    def ballot(g,a='AD',b='HH'):
        votes={v:'UU' for e in recurrent(g.edges) for v in g.answers[e]}
        votes.update(zip(g.answers[0,1],(a,b),strict=True))
        return verify(g,votes)
    for c,f in product(map(''.join,product('ADHU',repeat=2)),repeat=2):
        stats=ballot(g,c,f)
        assert stats['forward']==(set(c)<=set('AD') and f=='HH')
        assert stats['reverse']==(set(f)<=set('AD') and c=='HH')
    stats=ballot(g)
    assert stats['fragile']==stats['equal']==stats['no_copy']==stats['worst_net']==1
    u=build(qs,{**links,(0,2):UNKNOWN})
    assert ballot(u)['forward']==0
    u=build(qs,{**links,(1,2):UNKNOWN})
    assert ballot(u)['forward']==1 and ballot(u)['worst_net']==ballot(u)['fragile']==0
    g.nodes[0]=(0,'1c','1f')
    assert ballot(g)['no_copy']==0
    # Vary reachability and the location of terminals without introducing
    # inaccessible vertices. Only recurrent edges have visible ratings.
    rng=Random(90157)
    for _ in range(600):
        qs=[0]
        links={}
        todo=[(0,1),(0,2)]
        limit=rng.randint(2,17)
        while todo:
            i,k=todo.pop(rng.randrange(len(todo)))
            if len(qs)<limit and rng.random()<.6:
                links[i,k]=len(qs)
                todo.extend((len(qs),j) for j in range(3) if j!=k)
                qs.append(k)
            else:
                links[i,k]=rng.choice([MERGED,UNKNOWN]+[j for j,q in enumerate(qs) if q==k])
        g=build(qs,links)
        votes={v:rng.choices('ADHU',k=2) for e in recurrent(g.edges) for v in g.answers[e]}
        stats=verify(g,votes)
        g.answers={e:v[::-1] for e,v in g.answers.items()}
        g.nodes=[(q,f,c) for q,c,f in g.nodes]
        flipped=verify(g,votes)
        assert stats['net']==-flipped['net'] and stats['forward']==flipped['reverse']
    print('PASS 256 ballot pairs and 600 graphs in both orientations')

if __name__=='__main__':test()

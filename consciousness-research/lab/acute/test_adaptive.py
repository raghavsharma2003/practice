from random import Random
from types import SimpleNamespace
from collections import Counter
from control_query import schedule,wanted
from adaptive import values,compare
from review.control.control_ref import audit
from recurrence_graph import UNKNOWN,MERGED,reach

def test():
    rng=Random(23052)
    assert values(-1,{})==audit(-1,{})
    for _ in range(300):
        n=rng.randint(1,30)
        e={(i,k):rng.randrange(-2,n) for i in range(n) for k in range(2)}
        ix={u:i for i,u in enumerate(sorted(v for v in reach(e,0) if v>=0))}
        e={(ix[i],k):ix.get(j,j) for (i,k),j in e.items() if i in ix}
        actual=values(0,e)
        assert actual==audit(0,e)
    bank=('A','B','C')
    r=dict(bank=bank)
    c=('c','f')
    assert list(wanted(bank,c,{}))==[('A',x,q) for q in 'BC' for x in c]
    g=SimpleNamespace(nodes=[(0,*c)],ids={(0,*c):0},origin=r,begin=0,
                      edges={(0,1):UNKNOWN,(0,2):MERGED})
    seen={('A',x,q):x if q=='B' else 'equal' for x in c for q in 'BC'}
    def model(step,x,owners):
        assert len(x)==4 and owners==[0]*4 and step==1
        return [v if q=='A' else 'equal' for u,v,q in x]
    w=schedule([r],[c],seen.copy(),model)
    raw,expanded,size=compare(g,w,audit)
    assert size==2 and raw[4,64]==(0,3*4**63) and expanded[4,64]==(3**64,)*2
    w.pop(('B','c','C'))
    raw,expanded,size=compare(g,w,audit)
    assert size==1 and raw==expanded
    # Each generated key must be distinct and charged to exactly one origin.
    # Every answer creates two more candidate calls in its own branch.
    cells=[dict(bank=[j+x for x in 'ABC']) for j in '0123']
    for stop,total,expected in [(9,17,[5,4,4,4]),(3,200,[3]*4),(30,47,[12,12,12,11])]:
        roster=Counter()
        def fresh(step,x,owners):
            assert len(set(x))==len(x) and max(Counter(owners).values())<=4
            roster.update(owners)
            return ['/'.join(z) for z in x]
        known=schedule(cells,[c]*4,{},fresh,cap=total,per=stop,chunk=4)
        assert list(roster.values())==expected and len(known)==sum(expected)
    assert schedule([r],[('x','x')],{},None)=={}
    print('PASS adaptive extremum on 300 graphs and deterministic frontier schedules')

if __name__=='__main__':test()

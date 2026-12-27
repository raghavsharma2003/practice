"""How many unexpanded 40-state boundaries require any new model calls?

Treat previous question, visible answer, next question as the lookup key.
Check collision consistency against the complete token tape before reusing
a recorded branch. No ratings or witness selection.
"""
import sys
from collections import Counter,deque
from recurrence_stats import read,tokenizer
from recurrence_graph import UNKNOWN
from relay import controls,turns

def load(m,seed,k):
    t=tokenizer(m,1)
    calls={}
    graphs=read(m,seed,k,t,calls)
    end=controls(t)
    def short(x):
        return t.decode(x[:next((j for j,i in enumerate(x[:k]) if i in end),k)],
                        clean_up_tokenization_spaces=False)
    known={}
    pending=[]
    for g in graphs:
        bank=g.origin['bank']
        for i,(a,c,f) in enumerate(g.nodes):
            for b in range(3):
                if a!=b:
                    for s in (c,f):
                        key=(bank[a],s,bank[b])
                        row=dict(arm='C',bank=[bank[a],bank[b]])
                        pending.append((key,turns(m,row,1,s)))
    # Retokenize without using any of the recorded branch indices.
    toks=t([v for _,v in pending],add_special_tokens=True)['input_ids'] if pending else []
    for (key,_),x in zip(pending,toks,strict=True):
        record=tuple(x),tuple(calls[tuple(x)])
        assert known.setdefault(key,record)==record
    return graphs,{key:short(y) for key,(_,y) in known.items()}

def cover(g,known):
    bank=g.origin['bank']
    queue=deque(g.nodes[:1])
    expanded=set()
    unseen=set()
    one=set()
    frontier=set()
    while queue:
        u=queue.popleft()
        if u in expanded:continue
        expanded.add(u)
        a,c,f=u
        assert c!=f
        for b in range(3):
            if a==b:continue
            pair=[(bank[a],x,bank[b]) for x in (c,f)]
            missing=set(pair)-known.keys()
            one.update(pair)
            if missing:
                unseen.update(missing)
                frontier.add(u)
                continue
            v,w=(known[z] for z in pair)
            if u in g.ids:
                actual=g.edges[g.ids[u],b]
                target=-1 if v==w else g.ids.get((b,v,w),UNKNOWN)
                assert target==actual
            if v!=w:queue.append((b,v,w))
    assert set(g.nodes)<=expanded
    if UNKNOWN not in g.edges.values():
        assert not unseen and len(g.nodes)==len(expanded)
    return dict(old=len(g.nodes),new=len(expanded),expanded=len(expanded)-len(g.nodes),
                original_open=int(UNKNOWN in g.edges.values()),open_now=int(bool(unseen)),
                missing=len(unseen),observed=len(one-unseen),boundary=len(frontier)),unseen

def report(spec):
    m,seed,k=spec.split('.')
    graphs,known=load(m,int(seed),int(k))
    data,exits=zip(*(cover(g,known) for g in graphs))
    print(spec,'totals',dict(sum((Counter(r) for r in data),Counter())),
          'largest',max(r['new'] for r in data),'known',len(known),
          'additional unique inputs for next frontier',len(set.union(*exits)))

if __name__=='__main__':
    for s in sys.argv[1:]:report(s)

"""Coverage at the frozen cap, without reading or assigning any story label."""
from collections import Counter
import sys
from recurrence_stats import read,tokenizer
from recurrence_graph import MERGED,UNKNOWN,recurrent
from fair_order import exact
from fractions import Fraction

def report(m,s,k):
    t=tokenizer(m,1)
    g=read(m,s,k,t,{})
    print(m,s,k,'state counts',sorted(Counter(len(z.nodes) for z in g).items()))
    flags=Counter()
    labels=set()
    for z in g:
        edges=recurrent(z.edges)
        ss=exact(z.begin,z.edges,{e:0 for e in edges})
        labels.update(v for e in edges for v in z.answers[e])
        flags['cyclic']+=bool(edges)
        flags['open']+=UNKNOWN in z.edges.values()
        flags['immediate']+=z.begin==MERGED
        for a in ['unknown','survive','merge']:flags[a]+=Fraction(ss[a])
    print('cyclic displays',len(labels),'graphs and total fair masses',
          {a:float(v) for a,v in flags.items()})
if __name__=='__main__':
    for spec in sys.argv[1:]:
        m,s,k=spec.split('.')
        report(m,int(s),int(k))

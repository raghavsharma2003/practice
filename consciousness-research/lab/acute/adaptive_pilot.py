"""No ratings. Bound erasure given any deterministic original loop."""
from collections import Counter
from recurrence_graph import recurrent
from recurrence_coverage import load
from adaptive import compare,passes
import sys

def run(spec):
    m,s,k=spec.split('.')
    graphs,known=load(m,int(s),int(k))
    out=Counter()
    for g in graphs:
        a,b,n=compare(g,known,denoms=(4,),horizons=(64,))
        out['states']+=n
        if not recurrent(g.edges):continue
        out['loop']+=1
        for name,y in zip(('old','reuse'),(a,b),strict=True):
            low,high=map(passes,y[4,64])
            out[name]+=high
            out[name+'_open']+=low-high
    print(spec,dict(out))

if __name__=='__main__':
    for s in sys.argv[1:]:run(s)

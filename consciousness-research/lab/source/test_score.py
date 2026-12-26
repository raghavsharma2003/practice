"""Regression checks on the scoring rules. Does not touch a model."""
import numpy as np
from scipy.special import softmax,logsumexp
from analyze import measure,match,summarize,random
from audit import vertices,min_contamination

def regression():
    rng=np.random.default_rng(472)
    for _ in range(40):
        weights=rng.dirichlet(np.ones(4))
        p=weights@vertices
        full=np.broadcast_to(np.stack([1-p,p],1),(2,3,2))
        assert min_contamination(full*rng.uniform(size=(2,3,2)))<1e-8
        p=rng.uniform(.7,1.,3)
        # In this part of the cube the parity facet is violated.
        full=np.broadcast_to(np.stack([1-p,p],1),(2,3,2))
        assert abs(min_contamination(full)-(p.sum()-2))<1e-8
        c,z,y=rng.normal(size=(3,50))
        t=softmax(c)
        k=t@(np.log(t)-np.log(softmax(z)))
        u,a=match(c,c-logsumexp(c),y,k)
        assert abs(t@(np.log(t)-np.log(softmax(u)))-k)<1e-9 and a>0
    # All paired majorities can be wrong under a coherent mixture.
    p=vertices[1:].mean(0)
    assert np.allclose(p,2/3)
    # Off-pair non-response can further inflate the restricted probabilities.
    a=np.repeat(np.stack([.02*(1-p),p],1)[None],2,0)
    assert (a[:,:,1]/a.sum(2)).mean()>.99 and min_contamination(a)<1e-9

    ids=np.array([0,1])
    clean=np.array([6.,0.,-1.])
    l=clean-logsumexp(clean)
    right=measure(clean,l,clean,ids)
    wrong=measure(clean,l,clean[[1,0,2]],ids)
    blocks=[]
    for i in range(16):
        rows=[]
        for j in range(10):
            r=dict(clean=right,donor=wrong if j>=6 else right,joint=right,values=right)
            r['keys']=wrong if j<(5 if i<8 else 3) else right
            for s in random:
                r[s]=dict(right,dose=r['keys']['dose'])
                r[s+'-raw']=right
            rows.append(r)
        blocks.append(dict(rows=rows,ids=[ids]*10))
    x=summarize(blocks)
    assert not x['checks']['rank'] and x['arms']['keys']['wrong_count']==64
    assert x['arms']['donor']['ordinal_rank'][0]==1 and x['arms']['donor']['ordinal_recipient'][0]==0
    for b in blocks:
        for r in b['rows'][:6]:
            r['keys']=wrong
            for k in random:r[k]['dose']=wrong['dose']
    assert summarize(blocks)['gate']
    print('synthetic checks passed')
if __name__=='__main__':regression()

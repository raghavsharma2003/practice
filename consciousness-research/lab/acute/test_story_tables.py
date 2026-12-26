"""Synthetic trials only. No transfer questions or outcomes."""
from story_tables import *

def test():
    # Both ratios lie on inclusive cutoffs in decimal arithmetic.
    r=np.full(1536,1.05).mean()
    e=dose_edges(r,np.abs(np.array([.08/.10,1.]) - 1))
    assert max(e.values())<1e-12
    assert min(dose_edges(1.,np.array([.18,.22])).values())>.019
    for model in 'HR':
        p,q=[settings(model,['past4','middle','apart',.22],i) for i in (0,1)]
        assert p['indices']+q['indices']==list(range(0,1536,2))
    keys=[(r['control'],r['seed']) for r in p['arms']]
    rows=[{} for _ in range(1536)]
    keep=np.arange(768)%2==1
    texts={k:['H']*1536 for k in keys+[base,clean]}
    hits={k:np.ones((6,1536),bool) for k in keys+[clean]}
    for k in keys+[clean]:
        if k!=pulse:texts[k][::2]=['A']*768
    texts[clean][::4]=['H']*384
    index={'A':tuple('AD'),'H':tuple('HH')}
    scores=metrics(rows,texts,hits,keep,index)
    assert scores[pulse]['strict'].all()
    assert not scores[reverse]['strict'].any()
    measurements={k:np.ones((1536,8))*.1 for k in keys}
    d={k:[.1]*1536 for k in keys}
    extra=list(conditional(measurements,keep,d))
    cap=list(capacity(hits))
    tables=list(summaries(scores,keep,bootstrap('transfer')))
    assert all(gates(tables,extra,cap).values())
    k=keys[2]
    measurements[k][2::4]*=.6
    measurements[k][3::4]*=1.4
    extra=list(conditional(measurements,keep,d))
    assert abs(measurements[k].mean()/.1-1)<1.e-7
    assert not gates(tables,extra,cap)['matched']
    hits[pulse][5,::2]=False
    scores=metrics(rows,texts,hits,keep,index)
    assert not scores[pulse]['strict'].any() and not scores[pulse]['joint'].any()
    assert not gates(tables,extra,list(capacity(hits)))['capacity']
    from rowdose import select
    z=np.array([.01,.26,.37,.87,1.])
    chosen,e=select(z*z,lambda v:v*v,.90,10)
    assert np.max(abs(chosen-np.minimum(.9,z)))<.001
    assert e[-1]>.18
    print('PASS two shards, directional intersection, eligible self dose mismatch and swapped-add failure')

if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        m=sys.argv[1]
        r,b=ancestor(Path(sys.argv[2])/(m+'.ancestor.txt'),m,True)
        res=digest(Path(sys.argv[2])/(m+'.rowdose.txt'),m,dev=True)
        print('ancestor',len(r),len(b),'trials',len(res[1]))

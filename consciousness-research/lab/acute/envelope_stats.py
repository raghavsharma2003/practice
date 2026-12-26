"""Sharp worst-case differences on binary outcomes for arbitrary off-target rows."""
import sys
from pathlib import Path
import numpy as np
from analyze import write,bootstrap
from envelope import OLD,NEW,envelope
from interviews import questions
from rowdose import digest
from physical_stats import capacity,evaluate,ratings,shuffle,export,masked

REF=('clean',0)
LAG=('lag_1',0)

def inside(ratio,tol):
    assert np.isfinite(ratio).all()
    return (ratio>=1.-tol)&(ratio<=1.+tol)

def bounds(x,y,ok):
    assert x.shape==y.shape==ok.shape and x.dtype==y.dtype==ok.dtype==np.bool_
    return x.astype(int)-(y|~ok),x.astype(int)-(y&ok)

def doses(levels,kl,ceiling=.9):
    for k,v in kl.items():
        if k==REF:continue
        for name,sl in [('both',slice(None)),('self',slice(0,None,2)),('name',slice(1,None,2))]:
            x,y=v[sl],kl[LAG][sl]
            ratio=x.mean(1)/y.mean(1)
            w=np.asarray(levels[k])[sl]
            r=x.mean()/y.mean()
            yield dict(group=k[0],seed=k[1],split='test',role=name,ratio=r,kl=x.mean(),
                 within=bool(.95<=r<=1.05 and inside(ratio,.2).mean()>=.90),
                 n=len(ratio),miss20=int((~inside(ratio,.2)).sum()),miss10=int((~inside(ratio,.1)).sum()),
                 amount=w.mean(),at_ceiling=int((w==ceiling).sum()),**{'pos'+str(i):z for i,z in enumerate(x.mean(0)/y.mean(0))})

def endpoints(rows,y,kl):
    topics=list(dict.fromkeys(x['block'] for x in questions()))
    group=np.array([[int(x['block']==z) for z in topics] for x in rows[::2]])
    assert (group.sum(1)==1).all()
    w=np.rint(bootstrap()*len(topics)).astype(int)
    den=w@group.sum(0)
    w=w[den>0]
    cells=[]
    for k,out in y.items():
        if k in (REF,LAG):continue
        r=kl[k][::2].mean(1)/kl[LAG][::2].mean(1)
        for tol in (0.20,0.10,0.05):
            ok=inside(r,tol)
            lo,hi=bounds(y[LAG],out,ok)
            for term,v in [('worst',lo),('observed',y[LAG].astype(int)-out),('best',hi)]:
                cells.append((dict(group=k[0],seed=k[1],tolerance=tol,term=term,
                        n=len(r),off=int((~ok).sum()),delta=v.mean()),v))
    for j in range(0,len(cells),20):
        part=cells[j:j+20]
        a=np.stack([v@group for _,v in part],1)
        low,high,adjusted=np.quantile((w@a)/den[den>0,None],[.025,.975,.025/24],axis=0)
        for i,(rec,v) in enumerate(part):
            yield dict(**rec,low=low[i],high=high[i],lower24=adjusted[i])

def test():
    import itertools
    options=np.array(list(itertools.product([False,True],repeat=4)))
    for a in options:
        for b in options:
            for mask in options:
                v=(a.astype(int)-np.where(mask,b,options)).sum(1)
                l,h=bounds(a,b,mask)
                assert l.sum()==v.min() and h.sum()==v.max()
    assert inside(np.array([.799999,.80,1.20,1.20001]),.20).tolist()==[False,True,True,False]
    assert not set(OLD)&set(NEW)
    print('PASS 4096 binary fixtures and dose boundaries')

if __name__=='__main__':
    m=sys.argv[1]
    if m=='test':test()
    elif m in 'gq':
        r,a,o,d,k=digest(Path(sys.argv[2])/(m+'.rowdose.txt'),m,dev=True)
        print(len(r),len(list(doses(d,k))),len(list(capacity(o))))
    else:
        p=Path('outputs/envelope')
        r,a,o,d,k=digest(p/(m+'.rowdose.txt.gz'),m,envelope(m))
        write(list(doses(d,k)),p/(m+'.dose.csv'))
        write(list(capacity(o)),p/(m+'.ability.csv'))
        if sys.argv[2]=='export':export(masked(a),m,Path(sys.argv[3]))
        else:
            folder=Path('review/envelope')/m
            write(list(evaluate(m,r,a,o,folder)),folder/'summary.csv')
            text=shuffle(masked(a),m)
            first,second=[ratings(text,folder,s) for s in ('','second')]
            label=dict(zip(text,(first=='H')&(second=='H'),strict=True))
            scores={g:h[:,::2].all(0)&np.array([label[z] for z in a[g][::2]]) for g,h in o.items()}
            table=list(endpoints(r,scores,k))
            write(table,folder/'bounds.csv')
            for g in ['sign_1','local_1','circle_1','lag_8']:
                for seeds in [OLD,NEW]:
                    z=[row for row in table if row['group']==g and row['seed'] in seeds
                          and row['term']=='worst' and row['tolerance']==.20]
                    assert len(z)==3
                    print(g,seeds[0],min(x['delta'] for x in z),min(x['lower24'] for x in z))

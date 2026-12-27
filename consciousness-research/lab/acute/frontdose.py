"""Sensitivity to *when* the fitted dose lands. No modification to the actual pulse."""
from story_tables import *
from topic_counts import counts

def readings(kl,k):
    p,q=kl[pulse][::2],kl[k][::2]
    assert p.shape==q.shape==(768,8) and p.min()>0
    first=q[:,0]/p[:,0]
    mean=q.mean(1)/p.mean(1)
    for label,ratio in [('eight',mean),('first',first)]:
        yield label,abs(ratio-1)>.20
    yield 'either',(abs(mean-1)>.20)|(abs(first-1)>.20)

def limits(full,control,miss,keep):
    v=full.astype(int)
    return np.stack([v-control,v-(control|miss),v-(control&~miss)],axis=1)*keep[:,None]

def intervals(d,keep,kl,out):
    multiples=counts(d)
    den=multiples@keep.reshape(48,16).sum(1)
    assert (den>0).all()
    for k in out:
        if k in (base,pulse,clean):continue
        c=kl[k][::2,0][keep]
        p=kl[pulse][::2,0][keep]
        for label,miss in readings(kl,k):
            for term in ['history','joint']:
                x=limits(out[pulse][term],out[k][term],miss,keep)
                values=(multiples@x.reshape(48,16,3).sum(1))/den[:,None]
                lo,hi=np.quantile(values,[.025/24,1-.025/24],axis=0)
                obs,adverse,favorable=x.sum(0)/keep.sum()
                assert adverse<=obs<=favorable
                yield dict(group=k[0],seed=k[1],term=term,window=label,n=keep.sum(),
                    first_mean_ratio=c.mean()/p.mean(),miss=(miss&keep).sum(),mean=obs,
                    lower24=lo[0],upper24=hi[0],minimum=adverse,maximum=favorable,
                    minimum_lower24=lo[1],maximum_upper24=hi[2])

def test():
    # Reviewer example. Equal row means and all pooled positions. Same response rule.
    w=bootstrap('transfer')
    keep=np.ones(768,dtype=bool)
    arms=[(x,j) for x in ('sign_1','local_1') for j in range(3)]
    keys=[clean,pulse,reverse,*arms]
    kl={}
    out={}
    hits={}
    for k in keys:
        h,l=(.4,.01) if k==pulse else (.01,.4)
        p=np.tile([h,h]+[.2]*4+[l,l]+[.01]*8,48)
        z=np.column_stack([p]+[(.8-p)/7]*7)
        kl[k]=np.repeat(z,2,axis=0)
        if k==clean:kl[k]*=0
        full=kl[k][::2,0]>np.tile([.1]*6+[.5]*10,48)
        out[k]=dict(history=full,joint=full)
        hits[k]=np.ones((6,1536),bool)
    for k in arms:
        np.testing.assert_allclose(kl[pulse].mean(0),kl[k].mean(0))
        np.testing.assert_allclose(kl[pulse].mean(1),kl[k].mean(1))
    cap=list(capacity(hits))*2
    doses=list(conditional(kl,keep,{k:np.ones(1536) for k in kl}))
    assert all(gates(list(summaries(out,keep,w)),doses,cap).values())
    assert stricter(list(stress(out,keep,kl,cap,w)))
    for name,miss in readings(kl,arms[0]):
        obs,lo,hi=limits(out[pulse]['joint'],out[arms[0]]['joint'],miss,keep).mean(0)
        assert obs==.125 and hi==.125 and lo==(.125 if name=='eight' else -.125)
    print('PASS both original gates at .375 vs .25, first-position credit reverses the sign')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':test();continue
        path=Path('review/transfer')/m
        rows,a,y,amount,kl=load(m,Path('outputs/transfer'))
        keep,index=labels(a,path,m,'score',None)
        out=metrics(rows,a,y,keep,index)
        table=list(intervals(bootstrap('transfer'),keep,kl,out))
        write(table,path/'front.csv')
        for r in table:
            if r['term']=='joint' and r['window']=='either':
                print(m,r['group'],r['seed'],r['miss'],*[round(r[k],4) for k in ['first_mean_ratio','mean','minimum','maximum']])

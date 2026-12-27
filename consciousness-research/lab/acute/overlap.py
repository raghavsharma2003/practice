"""Information in the unfixed suffix under maximum four-way prefix agreement."""
import sys,json
from pathlib import Path
import numpy as np
from binary import lower
from channel_stats import draws
from topic_counts import counts
from analyze import write

LEVEL=.025/76

def balance(logp):
    # 1/2 - posterior entropy in bits with a fair prior on the speakers.
    lp=logp-np.logaddexp.reduce(logp,axis=-1,keepdims=True)
    return .5+(np.exp(lp)*lp).sum(-1)/np.log(2.)

def term(lp,end,k):
    # Samples, items, positions, scoring network, speaker. Absorb after first stop.
    assert lp.shape==(*end.shape,2,2) and 0<=k<=end.shape[-1]
    assert np.isfinite(lp).all() and lp.max()<=1e-9
    keep=np.cumsum(end,axis=2)-end==0
    z=lp*keep[...,None,None]
    prefix=z[:,:,:k].sum(2)
    rest=z[:,:,k:].sum(2)
    log_w=prefix.min((-2,-1))
    log_sum=np.logaddexp.reduce((prefix+rest).reshape(*end.shape[:2],4),axis=-1)
    A=np.exp((log_w-log_sum)[...,None]+np.log(2.)+np.logaddexp.reduce(rest,axis=-1))
    B=A.mean(-1)
    p,q=np.moveaxis(A*balance(rest),-1,0)
    T=p-q
    assert B.min()>=0 and B.max()<=1+1e-10 and (abs(T)<=B+1e-10).all()
    if k==0:np.testing.assert_allclose(B,1,atol=1e-10,rtol=0)
    if k==end.shape[-1]:np.testing.assert_allclose(T,0,atol=1e-10)
    return T,B

def combine(a,b,i):
    # First three draws by clean, next three by altered. Keep each draw with its cross-scores.
    own=b['own']
    cx=b['cross']
    assert np.array_equal(own,a['lp'])
    clean=np.concatenate((own[0],cx[0,i-1]))
    altered=np.concatenate((cx[1,i-1],own[i]))
    end=np.isin(np.concatenate((a['ids'][0],a['ids'][i])),b['special'])
    logp=np.stack((clean,altered),axis=-2)
    assert logp.shape==(6,*own.shape[2:-1],2,2)
    return logp,end

def estimates(a,b):
    spec=json.loads(str(a['spec']))
    assert len(spec['arms'])+1==len(a['ids'])
    for i,arm in enumerate(spec['arms'],1):
        lp,end=combine(a,b,i)
        active=np.cumsum(end,2)-end==0
        score=balance((lp*active[...,None,None]).sum(2))
        original=(score[:3,:,0]-score[3:,:,1]).mean(0)
        for k in sorted({0,1,2,4,8,15,end.shape[-1]}):
            if k>end.shape[-1]:continue
            t,w=term(lp,end,k)
            yield dict(group=arm['control'],seed=arm['seed'],k=k),t.mean(0),w.mean(0),original

def table(a,b):
    weight=counts(draws())/12
    full={}
    for keys,t,w,orig in estimates(a,b):
        step=keys['k']
        assert t.shape==w.shape==(384,)
        if keys['group']=='lag_1':full[step]=t
        for comparison in (False,True):
            if comparison and keys['group']=='lag_1':continue
            delta=full[step]-t if comparison else t
            scale=2 if comparison else 1
            left=scale*lower(delta/scale,LEVEL)
            point=delta.mean()
            q=weight@delta.reshape(12,32).mean(1)
            lo,hi,adj=np.quantile(q,[.025,.975,LEVEL])
            yield dict(**keys,test='full_minus' if comparison else 'loss',estimate=point,
                       mass='' if comparison else w.mean(),conditional='' if comparison or w.sum()==0 else t.sum()/w.sum(),
                       original='' if comparison or step else orig.mean(),topic_lo=lo,topic_hi=hi,
                       mc_lower=left,topic_lower=adj,passes='' if step not in (1,4) else point>=.025 and min(left,adj)>0)

def test():
    rng=np.random.default_rng(91712)
    # 3 first tokens, of which the last absorbs. Four possible second tokens.
    for j in range(24):
        first=rng.dirichlet([.6,1.,.3],(2,2))
        tail=rng.dirichlet([.25,1.,1.,.4],(2,2,2))
        if j%2:tail[1]=tail[0]
        paths=[(x,y) for x in range(2) for y in range(4)]+[(2,None)]
        lp=np.stack([np.stack([np.log(first[:,:,x]),np.log(tail[:,:,x,y]) if x<2
                              else -rng.uniform(1,20,(2,2))]) for x,y in paths])[:,None]
        ends=np.zeros((9,1,2),bool)
        ends[-1,0,0]=True
        joint=np.concatenate([(first[:,:,:2,None]*tail).reshape(2,2,8),first[:,:,2:]],axis=-1)
        mixture=joint.mean((0,1))
        def js(pair):
            return .5*(pair*np.log2(pair/pair.mean(0))).sum()
        v=first.min((0,1))
        exact=[js(joint[0])-js(joint[1]),
               sum(v[i]*(js(tail[0,:,i])-js(tail[1,:,i])) for i in range(2)),0.]
        if j%2:assert exact[1]==0
        for k,mass in enumerate([1.,v.sum(),joint.min((0,1)).sum()]):
            t,w=term(lp,ends,k)
            np.testing.assert_allclose([mixture@t[:,0],mixture@w[:,0]],[exact[k],mass],atol=1e-13,rtol=0)
            neg,u=term(lp[:,:,:,::-1],ends,k)
            np.testing.assert_allclose(neg,-t,atol=1e-13)
            np.testing.assert_allclose(w,u,atol=1e-13)
    print('PASS exact common mass, independent JS sums, pure prefix effects, reversal and termination')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':test();continue
        tiny=m in 'gq'
        root=Path('/tmp/ordertrial') if tiny else Path('outputs/order')
        source=root if tiny else Path('order_inputs')
        with np.load(source/(m+'.npz')) as a,np.load(root/(m+'.order.npz')) as b:
            if tiny:
                print('smoke',len(list(estimates(a,b))))
                continue
            out=list(table(a,b))
            assert len(out)==19*7
            write(out,root/(m+'.overlap.csv'))
            for r in out:
                if r['group']=='lag_1':print(m,r['k'],*[round(r[k],5) for k in ['mass','estimate','mc_lower','topic_lower']])

"""Two independent messages, one from each role. Can the old ranking match them?"""
from pathlib import Path
import json,sys,itertools
import numpy as np
from binary import lower
from channel_stats import draws
from analyze import write
from topic_counts import counts

LEVEL=.05/100

def evidence(lp,end):
    assert lp.shape==(*end.shape,2)
    active=np.cumsum(end,axis=-1)-end==0
    a,b=np.moveaxis((lp*active[...,None]).sum(-2),-1,0)
    return a-b

def statistic(own,other):
    i,j=np.triu_indices(3,1)
    assert own.shape==other.shape and own.shape[0]==3
    d=np.tanh(own*.5)
    diff=d[i]-d[j]
    opt=np.abs(diff)*.5
    reg=opt-.5*diff*np.sign(other[i]-other[j])
    keep=np.minimum(abs(own[i]-own[j]),abs(other[i]-other[j]))>=.01
    return opt.mean(0),reg.mean(0),(keep*reg).mean(0)

def limits(x,maxval,reverse=False):
    z=2*x/maxval-1
    if reverse:return maxval*(1-lower(-z,LEVEL))/2
    return maxval*(1+lower(z,LEVEL))/2

def measure(x,y):
    ids=x['ids']
    cfg=json.loads(str(x['spec']))
    end=np.isin(ids,y['special'])
    own=y['own']
    assert np.array_equal(own,x['lp'])
    assert own.shape==(*ids.shape,2) and np.isfinite(own).all()
    cx=y['cross']
    assert cx.shape==(2,len(own)-1,*own.shape[1:]) and np.isfinite(cx).all() and cx.max()<=1.e-9
    obs=evidence(own,end)
    first=y['first']
    assert first.shape==(len(own)-1,ids.shape[2],4)
    assert np.min(first)>=0 and np.max(first)<=1+1.e-9
    assert np.array_equal(first[:, :,0],np.broadcast_to(first[0,:,0],first[:,:,0].shape))
    assert (first[:,:,:2]>=.5-1.e-10).all()
    assert (first[:,:,1]>=first[:,:,2]-1.e-10).all() and (first[:,:,0]>=first[:,:,3]-1.e-10).all()
    for j,arm in enumerate(cfg['arms']):
        c,q,t,r=first[j].T
        for rev,a,b,v,u in [(False,j+1,0,q,t),(True,0,1,c,r)]:
            score=evidence(cx[b,j],end[a])
            win,reg,safe=statistic(obs[a],score)
            assert np.all((win>=0)&(win<=2/3+1.e-12)&(reg>=0)&(reg<=2*win+1.e-12))
            yield dict(group=arm['control'],seed=arm['seed'],direction='reverse' if rev else 'forward',
                first_opt=v.mean(),first_other=u.mean(),first_regret=(v-u).mean()),win,reg,safe

def table(x,y):
    w=counts(draws())
    for rec,win,reg,safe in measure(x,y):
        scores=np.stack([win,reg],1).reshape(12,32,2).mean(1)
        low,high=np.quantile(w@scores/12,[LEVEL,1-LEVEL],axis=0)
        lo=limits(reg,4/3)
        hi=limits(reg,4/3,True)
        enough=limits(win,2/3) if rec['direction']=='forward' else None
        yield dict(**rec,optimal=.5+win.mean(),other=.5+(win-reg).mean(),regret=reg.mean(),
            robust01=safe.mean(),mc_lo=lo,mc_hi=hi,topic_lo=low[1],topic_hi=high[1],
            mc_advantage='' if enough is None else enough,topic_advantage=low[0],
            enough=(enough>=.25 and low[0]>=.25) if enough is not None else '',
            small=hi<.05 and high[1]<.05,positive=lo>0 and low[1]>0)

def test():
    # Independently enumerate role assignments and triplets of unlabeled messages.
    p=np.array([.4,.2,.1,.3])
    q=np.array([.1,.2,.4,.3])
    lp=np.log(p/q)
    ix=np.array(list(itertools.product(range(4),repeat=3)))
    weight=((p+q)[ix]*.5).prod(1)
    for f in [lp,lp*12+8,-lp,np.zeros(4),np.array([1,1,0,-2])]:
        opt,reg,safe=statistic(lp[ix.T],f[ix.T])
        def exact(score):
            return .5+.5*((p[:,None]*q)*np.sign(score[:,None]-score)).sum()
        np.testing.assert_allclose([opt@weight+.5,(opt-reg)@weight+.5],[exact(lp),exact(f)])
        assert (safe<=reg).all()
    assert limits(np.zeros(384),4/3,True)<.05
    assert limits(np.full(384,.2),4/3)>.1
    assert limits(np.ones(384)/3,2/3)>.25
    path=np.array([[[1.,2.],[3.,2.],[5.,1.]]])
    assert evidence(path,np.array([[False,True,False]])).item()==0
    # A common tilt changes absolute AUC by making one shared response nearly certain.
    r=np.array([.01,1.,.01,.01])
    ps,qs=p*r/(p@r),q*r/(q@r)
    assert np.array_equal(lp.argsort(),np.log(ps/qs).argsort())
    assert abs(.5*((ps[:,None]*qs)*np.sign(lp[:,None]-lp)).sum())<.05
    print('PASS triplet estimator, common tilt, order reversal, ties, endpoint limits and censoring')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':test();continue
        directory=Path(sys.argv[2]) if m in 'gq' else Path('outputs/order')
        source=directory if m in 'gq' else Path('order_inputs')
        with np.load(source/(m+'.npz')) as a,np.load(directory/(m+'.order.npz')) as b:
            if m in 'gq':
                print(len(list(measure(a,b))))
                break
            rows=list(table(a,b))
            assert len(rows)==20
            write(rows,directory/(m+'.order.csv'))
            for r in rows[:2]:print(m,r)

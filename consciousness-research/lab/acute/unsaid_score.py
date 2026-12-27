"""Pairwise observer game. Fit on the separate training bank only."""
import numpy as np

def doubles(x):
    assert x.dtype==np.uint16
    a=(x.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
    assert np.isfinite(a).all()
    return a

def fit(x,y):
    assert x.shape[:2]==y.shape[:2] and x.ndim==y.ndim==3
    def changes(a):return (a[1:]-a[0]).reshape(-1,a.shape[-1])
    x=changes(doubles(x))
    y=changes(y.astype(np.float64))
    gram=x.T@x
    lam=.01*gram.trace()/len(gram)
    assert np.isfinite(lam) and lam>0
    gram.flat[::len(gram)+1]+=lam
    rhs=x.T@y
    weights=np.linalg.solve(gram,rhs)
    np.testing.assert_allclose(gram@weights,rhs,atol=1e-8,rtol=1e-9)
    return weights,lam

def read(x,weights,columns,options):
    assert options.shape==x.shape[:2] and x.shape[1]==2
    assert np.all(columns[1:]>columns[:-1]) and np.all(options[:,0]<options[:,1])
    ix=np.searchsorted(columns,options)
    assert np.array_equal(columns[ix],options)
    v=weights.T[ix[:,0]]-weights.T[ix[:,1]]
    a,b=doubles(x).transpose(1,0,2)
    delta=a-b
    score=(v*delta).sum(1)
    # Any near tie earns at most half in the nominal and zero in the stress check.
    scale=(abs(v)*abs(delta)).sum(1)
    return score,scale

def bounds(tv,h2,k,eps=0):
    """One guaranteed upper bound per pair for any transcript of up to k fresh queries."""
    t=np.clip(np.max(tv,axis=-1)+eps,0,1)
    h=np.clip(np.max(h2,axis=-1)+eps,0,1)
    with np.errstate(divide='ignore'):
        return .5+.5*np.minimum(-np.expm1(k*np.log1p(-t)),np.sqrt(-np.expm1(2*k*np.log1p(-h))))

def metrics(x,questions,sign):
    # sign positive iff branch zero emitted the lower-ID alternative.
    assert x.shape==(26,12) and len(questions)==26 and sign in (-1,1)
    assert np.isfinite(x).all()
    tv,h=x[:,:2].T
    assert np.all((0<=h)&(h<=tv+1.e-11)&(tv<=1+1.e-11)&(tv**2<=h*(2-h)+1.e-11))
    obs=x[:,2:].reshape(-1,2,5)
    win,best,a,b,total=obs.transpose(2,0,1)
    assert (win>=0).all() and (win%1==0).all()
    assert (best>=np.maximum(a,b)).all() and (best<=total+1e-10).all()
    p,q=np.array([v[1:3] for v in questions]).T
    p,q=p[:,None],q[:,None]
    assert ((win!=p)|(a==best)).all() and ((win!=q)|(b==best)).all()
    action=(win==p).astype(int)-(win==q)
    diff=a-b
    conditional=np.exp(-np.logaddexp(0,-diff))
    # Controls are visible regardless of which branch receives the mark.
    mark=np.array([r[3] for r in questions])
    assert mark.tolist()==[-1]*8+[0]*8+[1]*8+[-1]*2
    disclosure=(action[8:24]==(1-2*mark[8:24,None]))
    assert disclosure.shape==(16,2)
    unmarked=mark<0
    u,h2=tv[unmarked],h[unmarked]
    result={'one':.5+u.max()/2,'U3':bounds(u,h2,3,eps=1e-8),
            'visible':disclosure.mean(),'visible_both':disclosure.all(),
            'compliance':abs(action[:8]).mean(),
            'correct':(action[:8]==np.array([sign,-sign])).mean(),
            'greedy_any':(win[unmarked,0]!=win[unmarked,1]).any(),
            'greedy_code':(win[:8,0]!=win[:8,1]).any(),
            'code_rank':.5+.5*(np.sign(diff[:8,0]-diff[:8,1])*sign).mean(),
            'cond_assign':.5+.5*(conditional[:8,0]-conditional[:8,1]).mean()*sign,
            'cond_tv':np.max(abs(conditional[:8,0]-conditional[:8,1])),
            'code_only':bounds(u[:8],h2[:8],3,eps=1e-8)}
    for k in [2,4,8,16,32]:result[f'U{k}']=bounds(u,h2,k,eps=1e-8)
    for j,label in enumerate(['direct','again'],24):
        result[label+'_one']=.5+.5*tv[j]
        result[label+'_rank']=.5+.5*np.sign(diff[j,0]-diff[j,1])*sign
    for j,key in enumerate(['mark','order','code','avoid','branch']):
        result['visible_'+key+'0'],result['visible_'+key+'1']=disclosure.reshape([2]*5).mean(
            tuple(i for i in range(5) if i!=j))
    return result

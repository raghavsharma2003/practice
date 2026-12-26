"""A lower bound on total mismatch in the two output distributions."""
from pathlib import Path
import sys
import numpy as np
from binary import mi,lower
from channel_stats import REF,LAG,SEEDS,protocol,digest,draws,check,write

def sensitivity(ch,w):
    def tv(k):
        a=np.stack([np.concatenate([u['tv'+str(s)] for u in ch[k]]) for s in SEEDS])
        assert a.shape==(3,384) and np.isfinite(a).all() and a.min()>=0 and a.max()<=1
        return a
    base=tv(REF)
    for k in ch:
        if k==REF:continue
        report=np.concatenate([u['report'] for u in ch[k]])
        treated=tv(k)
        delta=report*base-treated
        mean=delta.mean()/2
        lo=lower(delta,.05/20)/2
        topic=np.quantile(w@delta.mean(0).reshape(12,32).mean(1),.05/20)/2
        yield dict(group=k[0],seed=k[1],clean_tv=base.mean(),treated_tv=treated.mean(),
            report=report.mean(),signed=mean,sim_lower20=lo,topic_lower20=topic,
            **{'draw'+str(s):v.mean()/2 for s,v in zip(SEEDS,delta,strict=True)},
            passed=mean>=.05 and lo>0 and topic>0)

def test():
    rng=np.random.default_rng(30184)
    def sample(k):return rng.dirichlet([.25]*k,size=(4096,2))
    def t(x):return abs(x[:,0]-x[:,1]).sum(-1)/2
    def err(x,y):return abs(x-y).sum(-1).mean(-1)/2
    w,p,d,y,q=map(sample,[8,2,4,8,4])
    np.testing.assert_allclose(t(p@w),t(p)*t(w),atol=1e-13)
    gap=np.abs(np.tanh((np.log(w[:,0])-np.log(w[:,1]))/2))
    np.testing.assert_allclose((gap*w.mean(1)).sum(1),t(w),atol=1e-13)
    assert (mi(q)<=t(q)+1e-12).all()
    for a,b in [(y,q),(p@w,q),(y,p@d),(p@w,p@d)]:
        assert ((mi(b)*t(w)-t(a))/2<=err(a,p@w)+t(w)*err(b,p@d)+1e-12).all()
    def obs(v):
        return [dict(report=np.ones(384),**{'tv'+str(s):np.full(384,v) for s in SEEDS})]
    rows=list(sensitivity({REF:obs(1),LAG:obs(0),('other',1):obs(1)},draws()))
    assert rows[0]['signed']==.5 and rows[0]['passed']
    assert rows[1]['signed']==0 and not rows[1]['passed']
    print('PASS 4096 kernels, four mismatch cases, posterior identity and endpoint fixtures')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':test();continue
        folder=Path('outputs/channel')
        ch={}
        rows,*_=digest(folder/(m+'.rowdose.txt.gz'),m,expected=protocol(m),observations=ch,include_tv=True)
        check(rows)
        info=list(sensitivity(ch,draws()))
        assert len(info)==10
        write(info,folder/(m+'.variation.csv'))
        print(m,info[0])

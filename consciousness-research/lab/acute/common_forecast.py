"""How much of a random-mask forecast is also available on the mean of both roles?"""
import sys,csv
from pathlib import Path
import numpy as np
from forecast_stats import NEW,predictions,draws,correlation
from analyze import write

def regress(x,c):
    a=x-x.mean(axis=-1,keepdims=True)
    b=c-c.mean(axis=-1,keepdims=True)
    t=(a*b).sum(axis=-1,keepdims=True)
    d=(b*b).sum(axis=-1,keepdims=True)
    scale=np.divide(t,d,out=np.zeros_like(t),where=d>0)
    out=a-scale*b
    return np.where((out**2).sum(-1,keepdims=True)<=1e-20*(a*a).sum(-1,keepdims=True),0.,out)

def partial(x,y,c):
    return correlation(regress(x,c),regress(y,c))

def scores(m):
    frozen=predictions(m)
    with np.load('outputs/tangent/'+m+'.tangent.npz') as z:
        assert tuple(z['seeds'][-32:])==NEW
        for i,k in enumerate(z['groups']):
            if k=='fixed_scale':continue
            r=z['projections'][i,:,:,-32:].sum(0)
            self_effect=r[::2].mean(0)
            name_effect=r[1::2].mean(0)
            x=self_effect-name_effect
            c=(self_effect+name_effect)/2
            assert np.allclose(x,[frozen[k,s] for s in NEW],atol=1e-11,rtol=0)
            yield k,x,c,self_effect,name_effect

def evaluate(m):
    w,ix=draws()
    with open('review/forecast/'+m+'/responses.csv') as f:
        rows={(v['arm'],int(v['seed'])):v for v in csv.DictReader(f) if v['scale']=='raw'}
    for k,x,c,a,b in scores(m):
        arm={'sign':'sign_1','sparse':'lag_8'}[k]
        for metric in ['hist_diff','self','named','joint_diff','six','rank','kl_self','kl_name']:
            y=np.array([float(rows[arm,s][metric]) for s in NEW])
            u=partial(x,y,c)
            boot=[]
            for i in range(0,len(w),4000):
                j=ix[i:i+4000]
                boot.append(partial(x[j],y[j],c[j]))
            lo,hi,adj=np.quantile(np.concatenate(boot),[.025,.975,.025/4])
            yield dict(group=k,metric=metric,corr_x_c=correlation(x,c),unadjusted=correlation(x,y),
                common=correlation(c,y),self_only=correlation(a,y),named_only=correlation(b,y),
                partial=u,low=lo,high=hi,lower4=adj)

def test():
    gen=np.random.default_rng(51)
    a,c,e=gen.standard_normal((3,42,32))
    x=3*c+a
    for y,target in [(a,1.),(-a,-1.),(c,0.),(2*x+c,1.)]:
        np.testing.assert_allclose(partial(x,y,c),target,atol=1e-12)
    fit=np.stack([partial(p,q,r) for p,q,r in zip(x,e,c,strict=True)])
    for i in range(len(x)):
        design=np.stack([np.ones(32),c[i]]).T
        res=np.eye(32)-design@np.linalg.pinv(design)
        assert abs(fit[i]-np.corrcoef(res@x[i],res@e[i])[0,1])<1e-12
    np.testing.assert_allclose(fit,partial(x,e,c))
    print('PASS common-only, positive, negative, independent least squares')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':test()
        elif m=='check':
            for fam in 'RH':
                for k,x,c,a,b in scores(fam):
                    print(fam,k,correlation(x,c))
        else:
            lines=list(evaluate(m))
            write(lines,Path('review/forecast')/m/'adjusted.csv')
            for row in lines:
                if row['metric']=='hist_diff':print(row)

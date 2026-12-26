"""What can be forecast from the clean computational graph? No fitted coefficients."""
from pathlib import Path
import json,gzip,sys,itertools
import numpy as np
from analyze import write
from tangent import OLD,NEW,GROUPS,REGIONS

def variance(w,k):
    n=w.shape[1]
    p=k/n
    v=np.square(w).sum()
    correction=(w.sum(1)**2).sum()/n
    return dict(full=w.sum(),var_sign=v,mean_fixed=w.sum()*np.sqrt(p),
                var_fixed=(1-p)*n/(n-1)*(v-correction))

def anatomy(coef):
    for name,selection in [('both',slice(None)),('rest',slice(2,3))]:
        a=coef[:,selection].sum(1)
        var=variance(a,a.shape[1]//8)
        v=var['var_sign']
        assert v>0
        share=np.sort((a**2).ravel())[::-1]/v
        u=coef.transpose(1,0,2).reshape(3,-1)
        credit=u@a.ravel()/v
        assert abs(credit[selection].sum()-1)<1.e-8
        yield dict(window=name,**var,effective=1/(share@share),
            **{'top'+str(i):share[:i].sum() for i in [1,10,100,1000]},
            **{'credit_'+s:x for s,x in zip(REGIONS,credit,strict=True)},
            **{'own_'+s:(x@x)/v for s,x in zip(REGIONS,u,strict=True)})

def predict(data):
    y=data['projections']
    seeds=data['seeds']
    assert tuple(data['groups'])==GROUPS and tuple(data['regions'])==REGIONS
    x=y[:,:,::2]-y[:,:,1::2]
    for group,z in zip(GROUPS,x,strict=True):
        for window,p in [('both',z.sum(0)),('rest',z[2])]:
            for s,v in zip(seeds,p.mean(0),strict=True):yield dict(window=window,group=group,seed=s,forecast=v)

def corr(a,b):
    x,y=a-a.mean(-1,keepdims=True),b-b.mean(-1,keepdims=True)
    num=(x*y).sum(-1)
    den=np.sqrt((x*x).sum(-1)*(y*y).sum(-1))
    assert (den>0).all()
    return num/den

def ranks(x):
    delta=x[:,None]-x
    return (delta>0).sum(1)+.5*(delta==0).sum(1)

def relation(x,y,index):
    lo,hi,adj=np.quantile(corr(x[index],y[index]),[.025,.975,.025/4])
    return dict(r=corr(x,y),lo=lo,hi=hi,lower4=adj,rho=corr(ranks(x),ranks(y)),
                observed_sd=y.std(ddof=1),forecast_sd=x.std(ddof=1),
                rmse=np.sqrt(np.mean((x-y)**2)),observed_mean=y.mean(),forecast_mean=x.mean())

def past(m,data,table):
    with gzip.open(Path('outputs/seed_panel')/(m+'.point.txt.gz'),'rt') as f:
        first=json.loads(next(f))
        spec=first['spec']
        assert first['model']==m and json.loads(str(data['decisions']))==spec['decisions']
        assert list(data['seeds'])==list(OLD+NEW)
        clean=np.array(first['clean']['gap'])
        def paired(x):return (x[::2]-x[1::2]).mean()
        err=abs(clean-data['gap'])
        index=np.random.default_rng(310513).integers(len(OLD),size=(30000,len(OLD)))
        for cell in spec['conditions']:
            w=cell['window']
            strength=cell['strength']
            tests={}
            for arm in spec['arms']:
                z=json.loads(next(f))
                assert z['arm']==arm and z['cell']==cell
                tests[arm['control'],arm['seed']]=paired(np.array(z['raw']['gap'])-clean)
            for name in GROUPS:
                g='sign_1' if name=='sign' else 'lag_8'
                ref={r['seed']:r['forecast'] for r in table if (r['group'],r['window'])==(name,w)}
                x=strength*np.array([ref[s] for s in OLD])
                y=np.array([tests[g,s] for s in OLD])
                yield dict(window=w,group=name,**relation(x,y,index),base_error_max=err.max(),
                    base_error_mean=err.mean(),actual_dense=tests['lag_1',0])
        assert json.loads(next(f))==dict(complete=True) and not f.read()

def test():
    a=np.array([[3.,-2,5,-1],[1.,1,1,1]])
    theory=variance(a,2)
    masks=[[int(i in z) for i in range(4)] for z in itertools.combinations(range(4),2)]
    f=np.array([(a*np.array([x,y])).sum()*np.sqrt(2) for x in masks for y in masks])
    r=np.array([(a.ravel()*z).sum() for z in itertools.product([-1.,1.],repeat=8)])
    assert np.allclose([r.mean(),r.var(),f.mean(),f.var()],
                       [0,theory['var_sign'],theory['mean_fixed'],theory['var_fixed']])
    q=np.arange(64.)
    assert np.isclose(corr(q,1.-q),-1)
    assert np.allclose(ranks(np.array([1.,2.,1.])),[1.,2.5,1.])
    # Two large, opposing role contributions cancel before squaring.
    assert variance(a-a,2)['var_sign']==0.
    print('PASS 36 mask pairs, 256 signs, cancellation, ties and direction')

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:
        m=sys.argv[1]
        root=Path(sys.argv[2]) if m in 'gq' else Path('outputs/tangent')
        data=dict(np.load(root/(m+'.tangent.npz'),allow_pickle=False))
        table=list(predict(data))
        stats=list(anatomy(data['coeff']))
        print(m,len(table),[(r['window'],r['effective'],r['top100']) for r in stats])
        write(table,root/(m+'.forecast.csv'))
        write(stats,root/(m+'.variance.csv'))
        if m in 'RH':
            history=list(past(m,data,table))
            write(history,root/(m+'.comparison.csv'))
            for z in history:print(z['window'],z['group'],round(z['r'],3),round(z['lower4'],3))

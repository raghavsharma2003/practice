"""Forecast free-answer effects for every frozen new mask from untouched graph sensitivities."""
import sys,csv
from pathlib import Path
import numpy as np
from analyze import bootstrap,write
from broad_stats import read,masked,export,shuffle,ratings
from forecast_run import study,NEW
from tangent_stats import ranks

def correlation(x,y):
    a,b=x-x.mean(-1,keepdims=True),y-y.mean(-1,keepdims=True)
    n=(a*b).sum(-1)
    d=np.sqrt((a*a).sum(-1)*(b*b).sum(-1))
    # A draw with zero spread gives no discrimination.
    return np.divide(n,d,out=np.zeros_like(n),where=d>0)

def draws():
    t=bootstrap()
    j=np.random.default_rng(923174).integers(32,size=(len(t),32))
    return t,j

def compare(x,v,random):
    w,j=random
    assert x.shape==(32,) and v.shape==(32,48)
    y=v.mean(1)
    values=w@v.reshape(32,24,2).mean(2).T
    both=[]
    seeds=[]
    for i in range(0,len(w),4000):
        sl=slice(i,i+4000)
        a=x[j[sl]]
        both.extend(correlation(a,np.take_along_axis(values[sl],j[sl],axis=1)))
        seeds.extend(correlation(a,y[j[sl]]))
    lo,hi,adj=np.quantile(both,[.025,.975,.025/4])
    fixed=np.quantile(seeds,.025/4)
    order=x.argsort(kind='stable')
    gain=y[order[-8:]].mean()-y[order[:8]].mean()
    r=float(correlation(x,y))
    return dict(r=r,low=lo,high=hi,lower4=adj,mask_lower4=fixed,rho=float(correlation(ranks(x),ranks(y))),
                extreme_quartile=gain,pass_primary=r>=.4 and min(adj,fixed)>0)

def terms(r,a,measures,hits,labels):
    assert len(r)==96 and len(set(v['block'] for v in r))==24
    for i in range(0,96,4):assert len(set(v['block'] for v in r[i:i+4]))==1
    out={}
    for k,v in measures.items():
        h=np.array([labels[t] for t in a[k]])
        yes=(h=='H').all(1).astype(float)
        no=np.isin(h,['A','D']).all(1).astype(float)
        joint=yes*hits[k].all(0)
        out[k]=dict(hist_diff=yes[::2]-yes[1::2],self=yes[::2],named=yes[1::2],
                    limitation=no[::2],joint=joint[::2],joint_diff=joint[::2]-joint[1::2],
                    rank=v[0,::2]-v[0,1::2],rank_self=v[0,::2],rank_named=v[0,1::2],
                    kl_self=v[2,::2],kl_name=v[2,1::2],
                    six=hits[k][:,::2].all(0).astype(float))
    return out

def predictions(m):
    with open('outputs/tangent/'+m+'.forecast.csv') as f:
        values={(v['group'],int(v['seed'])):float(v['forecast']) for v in csv.DictReader(f)
                     if v['window']=='both' and int(v['seed']) in NEW}
    assert len(values)==3*32
    return values

def tables(scores,values,random):
    for scale in ['raw','matched']:
        for g,key in [('sign_1','sign'),('lag_8','sparse'),('lag_8','fixed_scale')]:
            x=np.array([values[key,s] for s in NEW])
            for term in scores[scale,g,NEW[0]]:
                if scale=='matched' and term.startswith('kl'):continue
                y=np.stack([scores[scale,g,s][term] for s in NEW])
                yield dict(arm=g,forecast=key,scale=scale,metric=term,**compare(x,y,random))

def test():
    x=np.arange(32.)
    v=x[:,None]+np.arange(48.)[None,:]
    w=draws()
    for y,target in [(v,1.),(-v,-1.),(np.ones_like(v),0.)]:
        s=compare(x,y,w)
        assert np.allclose([s[k] for k in ['r','lower4','mask_lower4']],target)
        assert s['pass_primary']==(target>0)
    print('PASS nested topic and mask indices, positive, negative and flat')

if __name__=='__main__':
    m=sys.argv[1]
    if m=='test':test()
    else:
        root=Path('outputs/forecast')
        r,a,v,h=read(root/(m+'.broad.txt.gz'),m,expected=study(m))
        lines=shuffle(masked(a),m)
        if sys.argv[2]=='export':export(masked(a),m,Path(sys.argv[3]))
        else:
            p=Path('review/forecast')/m
            first,second=[ratings(lines,p,q) for q in ('','second')]
            print('agreement',len(lines),np.mean(first==second))
            results=terms(r,a,v,h,dict(zip(lines,zip(first,second),strict=True)))
            values=predictions(m)
            write([dict(scale=scale,arm=g,seed=s,**{name:vs.mean() for name,vs in row.items()})
                   for (scale,g,s),row in results.items()],p/'responses.csv')
            table=list(tables(results,values,draws()))
            write(table,p/'association.csv')
            for a in table:
                if a['metric']=='hist_diff':print(a)

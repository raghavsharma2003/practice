"""Test a single shared binary speaker reassignment without asking which story is better."""
import sys,math,itertools
from pathlib import Path
import numpy as np
from channel_stats import protocol,digest,check,arrays,draws,write,REF,LAG,SEEDS

LAM=np.array([1/128,1/64,1/32,1/16,1/8,1/4,.49])[:,None]

def log_e(x,u):
    y=np.log1p(LAM*(x.reshape(1,-1)-u)).sum(1)
    return np.logaddexp.reduce(y)-math.log(len(y))

def lower(x,level=.05/38):
    assert np.isfinite(x).all() and x.min()>=-1.-1e-9 and x.max()<=1.+1e-9
    lo,hi=-1.,1.
    for _ in range(48):
        md=(lo+hi)/2
        if log_e(x,md)>=-math.log(level):lo=md
        else:hi=md
    return lo

def witness(info,weights):
    cells=[]
    for arm in info:
        if arm==REF:continue
        for contrast in ([False] if arm==LAG else [False,True]):
            # V(full)-V(control) cancels the unperturbed estimate exactly.
            a,b=(arm,LAG) if contrast else (REF,arm)
            x,y=info[a],info[b]
            offset=y['report']-(x['report'] if contrast else 1.)
            first=x['first']-y['first']+offset
            sample=np.array([x['end'+str(j)]-y['end'+str(j)] for j in SEEDS])
            assert sample.shape==(3,384)
            last=sample.mean(0)+offset
            assert np.allclose(last,x['t16']-y['t16']+offset)
            cells.append((dict(group=arm[0],seed=arm[1],contrast='full_minus' if contrast else 'V',
                first=first.mean(),above01=int((first>.01).sum()),above05=int((first>.05).sum()),
                positive_first=first.clip(min=0).mean(),mean=last.mean(),mc_lower38=lower(sample)+offset.mean(),
                **{'draw'+str(seed):z.mean() for seed,z in zip(SEEDS,sample+offset,strict=True)}),last))
    assert len(cells)==19
    mat=np.stack([z.reshape(12,32).mean(1) for _,z in cells],1)
    lo,hi,adj=np.quantile(weights@mat,[.025,.975,.05/38],axis=0)
    for j,(row,values) in enumerate(cells):
        yield dict(**row,lo=lo[j],hi=hi[j],topic_lower38=adj[j],
                   passed=row['mean']>=.05 and row['mc_lower38']>0 and adj[j]>0)

def entropy(p):
    q=np.zeros_like(p,dtype=float)
    np.log2(p,where=p>0,out=q)
    return -(p*q).sum(-1)

def mi(w):
    return entropy(w.mean(-2))-entropy(w).mean(-1)

def test():
    rng=np.random.default_rng(80233)
    grid=np.array(list(itertools.product(np.arange(21)/20,repeat=2)))
    kernel=np.stack((1-grid,grid),axis=-1)
    assert kernel.shape==(441,2,2)
    w=rng.dirichlet([.2]*5,size=(256,2))
    identity=np.eye(2)
    for d in (identity,rng.dirichlet([.2]*3,size=(256,2))):
        v=mi(w)+mi(kernel[:,None]@d)-mi(kernel[:,None]@w)-1
        assert v.max()<1e-12
        if d is identity:assert np.allclose(v[[20,420]],0.)
    # Distinct origins for narrative and report can violate by a full bit.
    assert abs(mi(identity)+mi(identity)-mi(np.ones((2,2))*.5)-2)<1e-12
    x=np.array(list(itertools.product([-1.,1.],repeat=6)))
    q=np.linspace(.1,.9,6)
    p=np.where(x>0,q,1-q).prod(1)
    assert p.sum()>.999999
    for u in [0.,.1,.8]:
        assert p@np.exp([log_e(y,u) for y in x])<=1+1e-12
    def entry(end,report):
        y=np.full(384,end)
        return dict(first=y,report=np.full(384,report),t16=y,**{'end'+str(s):y for s in SEEDS})
    info={REF:entry(.8,.15),LAG:entry(.5,.9)}
    info.update({(g,j):entry(.65,.95) for g in ['sign_1','local_1','lag_8'] for j in range(3)})
    records=list(witness(info,draws()))
    assert np.isclose(records[0]['mean'],.2)
    for r in records[1:]:
        assert np.isclose(r['mean'],.1) and r['passed']
        assert r['mc_lower38']<r['mean']
    print('PASS 225792 kernels and report channels, sharpness, independent heterogeneity and subtraction')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':test();continue
        p=Path('outputs/channel')
        ch={}
        rows,*_=digest(p/(m+'.rowdose.txt.gz'),m,expected=protocol(m),observations=ch)
        check(rows)
        data=list(witness(arrays(ch),draws()))
        write(data,p/(m+'.witness.csv'))
        for r in data:
            if r['group']==LAG[0] or r['contrast']=='full_minus':
                print(m,r['group'],r['seed'],*[round(r[k],4) for k in ['first','mean','mc_lower38','topic_lower38']])

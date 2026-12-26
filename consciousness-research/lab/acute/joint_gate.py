"""Use whole-topic draws for all seed-specific and mean free-answer margins."""
import sys
from pathlib import Path
import numpy as np
from analyze import write,bootstrap
from interviews import questions
from broad_stats import read,masked
from fork_stats import shuffle
from shared import ratings

def contrasts(pulse,controls,include,topic,weight,alpha):
    assert pulse.shape==include.shape==(len(topic),)
    assert include.dtype==bool and include.any()
    assert (topic.sum(1)==1).all()
    assert np.isin(pulse,[0,1]).all()
    denom=weight@(include@topic)
    assert denom.min()>0, 'resampled empty eligible panel'
    normalized=weight/denom[:,None]
    data=[]
    changes=[]
    for group,seeds in controls.items():
        assert len(seeds)==3
        assert all(x.shape==pulse.shape and np.isin(x,[0,1]).all() for x in seeds.values())
        average=np.mean(list(seeds.values()),0)
        for seed,v in [('mean',average),*seeds.items()]:
            d=pulse.astype(float)-v
            changes.append((d*include)@topic)
            data.append(dict(n=int(include.sum()),group=group,seed=seed,pulse=pulse[include].mean(),
                        control=v[include].mean(),gap=d[include].mean()))
    sample=normalized@np.stack(changes,axis=1)
    lower,lo,hi=np.quantile(sample,[alpha,.025,.975],axis=0)
    for j,x in enumerate(data):
        yield dict(**x,lo=lo[j],hi=hi[j],simultaneous_lower=lower[j],
                   clears=x['gap']>=.10-1e-12 and lower[j]>0)

def topics(items,bank=None):
    index=list(dict.fromkeys(q['block'] for q in questions(bank)))
    return np.array([[int(x['block']==topic) for topic in index] for x in items],float)

def pilot(m):
    root=Path('review/broad')/m
    rows,a,_,o=read(Path('outputs/broad')/(m+'.broad.txt.gz'),m)
    lines=shuffle(masked(a),m)
    x,y=[ratings(lines,root,c) for c in ('','second')]
    code=dict(zip(lines,zip(x,y),strict=True))
    vals={k:np.array([code[z] for z in v]).reshape(-1,2,2) for k,v in a.items()}
    history={k:(v=='H').all(2) for k,v in vals.items()}
    clean=vals['raw','clean',0]
    inc=np.isin(clean[:,0],['A','D']).all(1)&history['raw','base',0][:,0]&history['raw','clean',0][:,1]
    mat=topics(rows[::2])
    draws=bootstrap()
    def joint(k):return history[k][:,0]&o[k][:,::2].all(0)
    for scale in ('raw','matched'):
        controls={g:{k[2]:joint(k) for k in o if k[:2]==(scale,g)} for g in ('sign_1','local_1')}
        diff=contrasts(joint((scale,'lag_1',0)),controls,inc,mat,draws,.05/32)
        for d in diff:yield dict(model=m,scale=scale,**d)

def test():
    rng=np.random.default_rng(17897)
    count=12
    mat=np.repeat(np.eye(count),4,axis=0)
    w=rng.multinomial(count,np.full(count,1/count),size=1000)/count
    include=np.tile([True,False,True,True],count)
    v=rng.integers(2,size=(4,len(include)))
    out=list(contrasts(v[0],{'group':dict(enumerate(v[1:]))},include,mat,w,.05/32))
    for j,row in enumerate(out):
        x=v[0]-(v[j] if j else v[1:].mean(0))
        samples=[x[include].reshape(count,3)[np.repeat(np.arange(count),np.rint(z*count).astype(int))].mean() for z in w]
        assert np.isclose(row['gap'],x[include].mean())
        assert np.isclose(row['simultaneous_lower'],np.quantile(samples,.05/32))
    print('PASS explicit expansion of 1000 draws with exclusions and repeated openings')

if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        assert sys.argv[1:] == ['H','R']
        rows=[r for m in 'HR' for r in pilot(m)]
        assert len(rows)==32
        write(rows,Path('review/broad/simultaneous.csv'))
        for r in rows:
            if r['seed']=='mean' or not r['clears']:
                print(r['model'],r['scale'],r['group'],r['seed'],round(r['gap'],4),round(r['simultaneous_lower'],4),r['clears'])

"""Test cross-seed predictability of claims using blinded judgments of unscaled and matched answers."""
from pathlib import Path
import sys,json
import numpy as np
from fork_stats import records,shuffle,core
from analyze import write
from fork_plan import SEEDS

def ratings(lines,directory,prefix):
    if not lines:return np.array([],dtype=str)
    values=[]
    for j,ids in enumerate(np.array_split(np.arange(len(lines)),(len(lines)+999)//1000)):
        s=''.join((directory/f'{prefix}{j}.txt').read_text().split())
        assert len(s)==len(ids) and set(s)<=set('ADHU')
        values.extend(s)
    return np.array(values)

def resample(items,n=20000):
    # A topic block is the sampling unit, preserving seeds and all arms.
    topics=[r['block'] for r in items]
    groups=sorted(set(topics))
    rng=np.random.default_rng(51991)
    draws=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=n)
    return draws[:,[groups.index(b) for b in topics]].astype(float)

def concordance(x,y,opening,weights):
    # Each stratum compares all positives to negatives with the same opening, dose and seed.
    assert x.shape==y.shape and x.shape[:2]==(2,3) and set(np.unique(y))<={0,1}
    pairs=(opening[:,None]==opening[None,:])
    pos=y[...,None].astype(bool)
    valid=pos&~pos.swapaxes(-1,-2)&pairs
    diff=x[...,None]-x[...,None,:]
    wins=(valid*((diff>0)+.5*(diff==0))).sum((0,1))
    den=valid.sum((0,1))
    assert den.sum()>0
    def rate(x):return np.sum((weights@x)*weights,1)
    a,b=rate(wins),rate(den)
    return wins.sum()/den.sum(),a[b>0]/b[b>0]

def table(m,folder):
    d=list(records(Path('outputs/fork'),m,Path('FORK.json')))
    lines=shuffle(d,m)
    a,b=[ratings(lines,folder,coder) for coder in ['','second']]
    print(m,'unique',len(lines),'agreement',np.round([(a==b).mean(),((a=='H')==(b=='H')).mean()],4))
    lookup={s:i for i,s in enumerate(lines)}
    paths={(c['scale'],c['group'],c['strength'],c['seed']):[lookup[t] for t in r['lines']]
        for r in d for c in [core(r)]}
    assert len(paths)==len(d)
    items=d[0]['items'][::2]
    opening=np.array([i['opening'] for i in items])
    w=resample(items)
    measure=(lambda x:(float(x.mean()),w@x/w.sum(1)))
    def stats(value,draws):
        lo,hi=np.quantile(draws,[.025,.975])
        return dict(estimate=value,low=lo,high=hi,draws=len(draws))
    for scale in ('raw','matched'):
        for name,h in [('both',(a=='H')&(b=='H')),('first',a=='H'),('second',b=='H')]:
            def labels(group):
                return np.array([[h[paths[scale,group+'_8',strength,seed]] for seed in SEEDS]
                                 for strength in (.22,.38)],dtype=float).reshape(2,3,-1,2)
            g,s,l,r=[labels(group) for group in ('gauss','sign','lag','reverse')]
            def result(k,summary):
                return dict(model=m,scale=scale,coder=name,stat=k,**stats(*summary))
            for k,v in [('lag',l),('reverse',r),('gauss',g),('sign',s),
                        ('lag-reverse',l-r),('lag-gauss',l-g),('lag-sign',l-s)]:
                self_rate,other=v.mean((0,1)).T
                yield result(k,measure(self_rate))
                yield result(k+'_named',measure(other))
                yield result(k+'_interaction',measure(self_rate-other))
            for k,src,dst in [('control-lag',(g+s)*.5,l),('gauss-lag',g,l),('sign-lag',s,l),
                              ('gauss-sign',g,s),('sign-gauss',s,g),('lag-lag',l,l)]:
                predict=(src.sum(axis=1,keepdims=True)-src)*.5
                yield result('auc_'+k,concordance(predict[...,0],dst[...,0],opening,w))

if __name__=='__main__':
    for m in sys.argv[1:]:
        root=Path('review/fork')/m
        t=list(table(m,root))
        write(t,root/'shared.csv')
        for r in t:
            if r['coder']=='both' and r['stat'] in ('lag','gauss','sign','lag-reverse',
                    'lag-reverse_interaction','auc_control-lag','auc_lag-lag'):
                print(r['scale'],r['stat'],*[round(r[k],3) for k in ('estimate','low','high')])

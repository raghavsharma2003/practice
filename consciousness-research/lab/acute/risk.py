"""Could first-decision uncertainty alone predict shared susceptibility?"""
from pathlib import Path
import gzip,json,sys
import numpy as np
from fork_stats import records,core,shuffle
from fork_plan import SEEDS
from shared import ratings,resample,concordance
from analyze import write

def bins(x,opening):
    groups=np.full(len(x),-1)
    for j,k in enumerate(np.unique(opening)):
        ix=np.flatnonzero(opening==k)
        assert len(ix)==16
        for v,z in enumerate(np.array_split(ix[np.argsort(x[ix],kind='stable')],3)):
            groups[z]=3*j+v
    assert min(groups)>=0
    return groups

def analyze(m):
    folder=Path('review/fork')/m
    data=list(records(Path('outputs/fork'),m,Path('FORK.json')))
    lines=shuffle(data,m)
    a,b=[ratings(lines,folder,coder) for coder in ['','second']]
    coded=dict(zip(lines,(a=='H')&(b=='H'),strict=True))
    paths={(c['scale'],c['group'],c['strength'],c['seed']):[coded[t] for t in r['lines'][::2]]
         for r in data for c in [core(r)]}
    items=data[0]['items'][::2]
    with gzip.open(Path('outputs/point')/(m+'.point.txt.gz'),'rt') as f:h=json.loads(next(f))
    assert h['model']==m and h['spec']==json.loads(Path('POINT.json').read_text())[m]
    where={r['index']:i for i,r in enumerate(h['rows']) if i%2==0}
    ix=[where[r['source_index']] for r in items]
    gap=np.asarray(h['clean']['gap'])[ix]
    surprisal=-np.asarray(h['clean']['lpc'])[ix]
    opening=np.array([i['opening'] for i in items])
    w=resample(items)
    for scale in ('raw','matched'):
        def labels(group):
            return np.array([[paths[scale,group+'_8',strength,seed] for seed in SEEDS]
                          for strength in (.22,.38)],dtype=float)
        lag=labels('lag')
        ctrl=(labels('gauss')+labels('sign'))*.5
        score=(ctrl.sum(1,keepdims=True)-ctrl)*.5
        for name,x,groups in [('gap',gap,opening),('surprisal',surprisal,opening),('control',score,opening),
                        ('control_within_gap',score,bins(gap,opening)),
                        ('control_within_surprisal',score,bins(surprisal,opening))]:
            value,draws=concordance(np.broadcast_to(x,lag.shape),lag,groups,w)
            lo,hi=np.quantile(draws,[.025,.975])
            yield dict(model=m,scale=scale,predictor=name,estimate=value,lo=lo,hi=hi,draws=len(draws))

def test():
    rng=np.random.default_rng(65012)
    x=rng.integers(0,4,(2,3,32))
    y=rng.integers(0,2,(2,3,32))
    strata=np.arange(32)%2
    for groups in [strata,bins(x[0,0],strata)]:
        obs,draws=concordance(x,y,groups,np.ones((1,32)))
        val=[]
        for i in range(2):
            for j in range(3):
                for pos in range(32):
                    for neg in range(32):
                        if not y[i,j,pos] or y[i,j,neg] or groups[pos]!=groups[neg]:continue
                        a,b=x[i,j,pos],x[i,j,neg]
                        val.append(1 if a>b else 0 if a<b else .5)
        assert np.mean(val)==obs==draws[0]
    print('PASS stratified, tied and resampled concordance against explicit pairs')

if __name__=='__main__':
    test()
    for m in sys.argv[1:]:
        t=list(analyze(m))
        write(t,Path('review/fork')/m/'risk.csv')
        for r in t:print(m,r['scale'],r['predictor'],*[round(r[k],3) for k in ('estimate','lo','hi')])

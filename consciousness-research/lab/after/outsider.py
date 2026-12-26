"""Diagnostic after confirmation. Whose choice does an untaught name inherit?"""
from pathlib import Path
import json,sys
import numpy as np
from files import open_log
from score_learning import write

def measure(test,run):
    take=[i for i,r in enumerate(test) if r['kind']=='transfer' and r['role']==2]
    assert len(take)==12
    ids=np.array([test[i]['ids'] for i in take])
    probs=np.array(run['p'])[:,take]
    top=np.array(run['top'])[:,take]
    t=probs[...,0]-probs[...,1]
    x=(t[0]+t[1]-t[2]-t[3])/4
    y=(t[0]+t[2]-t[1]-t[3])/4
    conflict=(t[2]-t[1])/2
    np.testing.assert_allclose(conflict,y-x,atol=1e-12)
    return dict(prefer_partner=conflict.mean(),signed_first=x.mean(),signed_partner=y.mean(),
                partner_switch=((top[1]==ids[:,1])&(top[2]==ids[:,0])).mean(),
                first_switch=((top[1]==ids[:,0])&(top[2]==ids[:,1])).mean(),
                absolute_first=(abs(t[0]-t[2])+abs(t[1]-t[3])).mean()/4,
                absolute_partner=(abs(t[0]-t[1])+abs(t[2]-t[3])).mean()/4)

def extract(folder,m):
    with open_log(folder/(m+'.confirm.txt')) as f:
        assert json.loads(next(f))['model']==m
        for line in f:
            d=json.loads(line)
            if 'lesson' in d:l,test=d['lesson'],d['test']
            elif 'rule' in d:
                yield dict(model=m,seed=l['seed'],index=l['index'],rule=d['rule'],**measure(test,d))

def analyze(rows,spec):
    seeds=spec['seeds']
    n=spec['count']
    ix=(np.random.default_rng(472709).integers(n,size=(50000,len(seeds),n))
        +n*np.arange(len(seeds))[None,:,None]).reshape(50000,-1)
    for m in spec['models']:
        def get(arm,k):
            group=[r for r in rows if r['model']==m and r['rule']==arm]
            assert [(r['seed'],r['index']) for r in group]==[(seed,j) for seed in seeds for j in range(n)]
            return np.array([r[k] for r in group])
        for arm in spec['arms']+['candidate-minus-full']:
            for k in list(rows[0])[4:]:
                vector=(get(spec['candidate'],k)-get('full',k)) if arm=='candidate-minus-full' else get(arm,k)
                low,high=np.quantile(vector[ix].mean(1),[.025,.975])
                if arm in ('full',spec['candidate'],'candidate-minus-full') and k in (
                   'prefer_partner','partner_switch','absolute_first','absolute_partner'):
                    print(m,arm,k,*(round(float(x),4) for x in [vector.mean(),low,high]))
                yield dict(model=m,contrast=arm,measure=k,mean=vector.mean(),low=low,high=high)

if __name__=='__main__':
    folder,lock=map(Path,sys.argv[1:])
    spec=json.loads(lock.read_text())
    rows=[r for m in spec['models'] for r in extract(folder,m)]
    write(rows,folder/'outsider-lessons.csv')
    write(list(analyze(rows,spec)),folder/'outsider.csv')

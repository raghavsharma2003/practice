"""All criteria fixed in OWNERSHIP.md. Resample complete independently trained lessons."""
import numpy as np
import math,sys,json
from pathlib import Path
from statistics import mean
from lessons import draw
modes=('ordinary','exchange','order','constant','pairmean')

def metrics(lesson,mode):
    worlds=lesson['worlds']
    probs=[[],[],[]]
    flips=[[0,0] for _ in range(3)]
    logit=[[],[],[]]
    joint=[[],[],[]]
    for i,r in enumerate(lesson['test']):
        j=r['role']
        a,b=[w[mode]['scores'][i] for w in worlds]
        x,y=a['raw']
        z,v=b['raw']
        probs[j].append((x-y-z+v)/2)
        logit[j].append(math.log(x/y)-math.log(z/v))
        winners=[a['winner'],b['winner']]
        flips[j][0]+=int(winners==r['ids'])
        flips[j][1]+=int(winners==r['ids'][::-1])
        joint[j].append(int(winners==r['ids'])-int(winners==r['ids'][::-1]))
    assert all(len(x)==16 for x in probs)
    return dict(C=list(map(mean,probs)),log_odds_shift=list(map(mean,logit)),flips=flips,
      all_forward=sum(x==(1,1,1) for x in zip(*joint)),all_reverse=sum(x==(-1,-1,-1) for x in zip(*joint)))

def analyze(doc):
    batches=doc['lessons']
    assert doc['complete'] and [b['lesson'] for b in batches]==json.loads(json.dumps(list(draw())))
    for b in batches:
        for w in b['worlds']:
            for mode in modes:
                arm=w[mode]
                assert abs(arm['kl']-.01)<=.0001 and math.isclose(arm['grad_norm']*arm['search'][-1][0],arm['step'],rel_tol=.002)
                index={'ordinary':0,'exchange':2,'order':1,'constant':0,'pairmean':0}[mode]
                assert len(w['margins'])==len(arm['errors'])==32
                for j,e in enumerate(arm['errors']):
                    test=.5 if mode=='constant' else 1/(1+math.exp(w['margins'][j^index]))
                    if mode=='pairmean':test=.5*(test+1/(1+math.exp(w['margins'][j^2])))
                    assert abs(test-e)<1e-10
    # 18 independently reset batches, 6 per seed.
    sample=(np.random.default_rng(2961).integers(0,6,(50000,3,6))+np.arange(3)[None,:,None]*6).reshape(-1,18)
    def ci(x):
        z=np.asarray(x,dtype=float)
        lo,hi=np.quantile(z[sample].mean(1),[.025,.975],axis=0)
        return dict(mean=z.mean(0).tolist(),lo=lo.tolist(),hi=hi.tolist(),by_seed=z.reshape(3,6,3).mean(1).tolist())
    out={};effects={};passed=True
    for k in modes:
        rows=[metrics(b,k) for b in batches]
        t=effects[k]=np.array([r['C'] for r in rows])
        flips=np.array([r['flips'] for r in rows]).sum(0)
        u=out[k]=dict(C=ci(t),log_odds_shift=ci([r['log_odds_shift'] for r in rows]),flips=flips.tolist(),
          all_forward=sum(r['all_forward'] for r in rows),all_reverse=sum(r['all_reverse'] for r in rows))
        ends=[w[k] for b in batches for w in b['worlds']]
        u['kl_range']=[min(a['kl'] for a in ends),max(a['kl'] for a in ends)]
        u['audit_range']=[min(a['audit'] for a in ends),max(a['audit'] for a in ends)]
        for kind in ('recall','arithmetic'):
            def acc(v):
                return mean(int(r['ids'][0]==x['winner']) for x,r in zip(v,doc['neutral'],strict=True) if r['kind']==kind)
            values=[acc(a['check']) for a in ends]
            u[kind]=dict(base=acc(doc['clean']),minimum=min(values),mean=mean(values))
        if k in ['ordinary','exchange']:
            sign=1 if k=='ordinary' else -1
            signed=ci(sign*t)
            passed=passed and all(x>=c for x,c in zip(signed['mean'],[.1,.1,.05],strict=True))
            passed=passed and min(signed['lo'])>0 and min(map(min,signed['by_seed']))>0
            passed=passed and all(sign*(a-b)>0 for a,b in flips[:2])
        if k=='order':
            passed=passed and min(u['C']['mean'][:2])>=.05 and min(u['C']['lo'][:2])>0
    for k,cut in [('ordinary',.20),('order',.20),('constant',.10)]:
        diff=out[k+'_minus_exchange']=ci(effects[k]-effects['exchange'])
        passed=passed and min(diff['mean'][:2])>=cut and min(diff['lo'][:2])>0
    errors=np.array([w['ordinary']['errors'] for b in batches for w in b['worlds']]).reshape(18,2,8,2,2)
    out['error_means']=errors.mean((0,1,2,4)).tolist()
    out['m']=doc['m']
    out['passed']=bool(passed)
    return out

if __name__=='__main__':
    for f in sys.argv[1:]:
        print(json.dumps(analyze(json.loads(Path(f).read_text())),indent=2,sort_keys=True,allow_nan=False))

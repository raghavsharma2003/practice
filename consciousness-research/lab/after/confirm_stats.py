"""Paired inference on whole lessons. Never pool models, worlds, menu orders or seeds."""
from pathlib import Path
from files import open_log
import numpy as np
import json,hashlib,sys
from itertools import product
from record import sample,WORLDS
from score_learning import write
from score_projection import outcomes

def parse(file,model,spec,sha):
    with open_log(file) as f:
        meta=json.loads(next(f))
        assert meta['model']==model and meta['lock']==sha
        cal,audit=meta['calibration_and_audit']
        assert len(cal)==len(audit)==12 and len(set(cal+audit))==24
        for seed,j in product(spec['seeds'],range(spec['count'])):
            header=json.loads(next(f))
            assert header['lesson']==json.loads(json.dumps(sample(seed,j,True)))
            assert header['worlds']==[list(w) for w in WORLDS]
            train,test=header['train'],header['test']
            assert not {r['text'] for r in train}&{r['text'] for r in test}
            assert len(header['teacher_gap'])==len(train) and np.isfinite(header['teacher_gap']).all()
            assert len({r['text'] for r in train})==len(train)
            assert all(r['role'] in [0,1] and r['kind']=='learn' for r in train)
            for role in (0,1):assert sum(r['role']==role for r in train)==len(train)//2
            assert all(sum(r['kind']==kind for r in test)==n for kind,n in
                       [('transfer',36),('near',36),('open',36),('recall',36),('arithmetic',16)])
            for rule in spec['arms']:
                d=json.loads(next(f))
                assert d['rule']==rule
                alpha=np.array(d['alpha'])
                assert alpha.shape==(4,) and (alpha>0).all() and np.isfinite(alpha).all()
                path=np.array(d['path'])
                assert path.shape[1:]==(2,4) and np.isfinite(path).all()
                assert ((path[:,0]==d['norm'])&(abs(path[:,1]-d['kl'])<1e-6)).any(0).all()
                for policy in ('single','batch','frozen'):
                    run=d if policy=='single' else d[policy]
                    base=header['batch_base' if policy=='batch' else 'base']
                    a=d['frozen'] if policy=='frozen' else d
                    assert len(a['kl'])==len(a['audit'])==4 and np.isfinite(a['kl']+a['audit']).all()
                    assert np.array(run['top']).shape==(4,len(test))
                    yield dict(model=model,seed=seed,index=j,rule=rule,policy=policy,
                        kl=np.mean(a['kl']),worst=max(abs(np.array(a['kl'])/spec['doses'][model]-1)),
                        audit=np.mean(a['audit']),norm=np.mean(d['norm']),
                        **outcomes(test,base,run))
        assert json.loads(next(f))=={'complete':True} and not f.read().strip()

def estimates(rows,spec,bootstrap=50000):
    seeds=spec['seeds']
    n=spec['count']
    B=bootstrap
    rng=np.random.default_rng(472709)
    idx=(rng.integers(n,size=(B,len(seeds),n))+np.arange(len(seeds))[None,:,None]*n).reshape(B,-1)
    # Reusing the bootstrap labels across arms preserves all within-lesson dependence.
    counts=np.zeros((B,n*len(seeds)),dtype=float)
    np.add.at(counts,(np.arange(B)[:,None],idx),1/(n*len(seeds)))
    assert np.allclose(counts.sum(1),1.)
    family=2*len(spec['comparators'])*len(spec['models'])
    for model in spec['models']:
        for policy in ['single','batch','frozen']:
            selected=[r for r in rows if r['model']==model and r['policy']==policy]
            def values(rule,k):
                series=[r for r in selected if r['rule']==rule]
                assert [(r['seed'],r['index']) for r in series]==list(product(seeds,range(n)))
                return np.array([r[k] for r in series],dtype=float)
            keys=['leak','partner','new','own1','own2','joint','reverse','pnew',
                  'conditional','conditional_partner','self_conflict','other_conflict','agree',
                  'mass1','mass2','massnew','open_joint','name_gap','recall','arithmetic','kl','audit']
            for other in ['absolute']+spec['comparators']:
                x=np.stack([values(spec['candidate'],k) for k in keys],axis=1)
                if other!='absolute':
                    y=np.stack([values(other,k) for k in keys],axis=1)
                    x=(x-y)*np.array([-1 if k in ('leak','partner','new','conditional','conditional_partner','reverse','pnew')
                                       else 1 for k in keys])
                boot=counts@x
                limits=np.quantile(boot,[.025,.975,.025/family,1-.025/family],axis=0)
                for k,z,bounds in zip(keys,x.T,limits.T,strict=True):
                    yield dict(model=model,policy=policy,reference=other,measure=k,estimate=z.mean(),
                               low=bounds[0],high=bounds[1],sim_low=bounds[2],sim_high=bounds[3],
                               **{'s'+str(seed):v for seed,v in zip(seeds,z.reshape(len(seeds),n).mean(1),strict=True)})

def verify(rows,stats,spec):
    for m in spec['models']:
        primary=[r for r in rows if r['model']==m and r['policy']=='single']
        report={(r['reference'],r['measure']):r for r in stats if r['model']==m and r['policy']=='single'}
        def val(k,arm='absolute'):return report[arm,k]['estimate']
        findings=dict(calibration=max(r['worst'] for r in primary if r['rule'] in
                       [spec['candidate']]+spec['comparators'])<=.05,
                      own=min(val(k) for k in ['own1','own2'])>=.15,
                      retained=min(val(k,'full') for k in ['own1','own2'])>=-.05,
                      ability=min(val(k) for k in ['recall','arithmetic'])>=-.05,
                      switches=val('joint','full')>0)
        for c in spec['comparators']:
            findings[c]=bool(val('leak',c)>=(.1 if c=='full' else .05) and
                all(report[c,k]['sim_low']>0 and min(report[c,k]['s'+str(seed)] for seed in spec['seeds'])>0
                    for k in ['leak','partner']))
        print(m,'gates', {k:bool(v) for k,v in findings.items()})
        yield all(findings.values())

if __name__=='__main__':
    folder=Path(sys.argv[1])
    lock=Path(sys.argv[2]).read_bytes()
    spec=json.loads(lock)
    sha=hashlib.sha256(lock).hexdigest()
    assert spec['locked'] is True
    rows=[r for m in spec['models'] for r in parse(folder/(m+'.confirm.txt'),m,spec,sha)]
    stats=list(estimates(rows,spec))
    write(rows,folder/'confirm-lessons.csv')
    write(stats,folder/'intervals.csv')
    decisions=list(verify(rows,stats,spec))
    print('Meets joint primary gates',all(decisions))

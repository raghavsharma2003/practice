"""Read every seed, arm and dose in plan order, pair at the lesson level."""
import json,sys
from pathlib import Path
import numpy as np
from dose import CORE,ARMS,CONFIG,DOSES
from learning import DEVS
from record import sample,WORLDS
from score_learning import write,score

def read(path,m):
    with path.open() as f:
        assert json.loads(next(f))['model']==m
        for seed in DEVS:
            inputs=None
            for dose in DOSES:
                a,b=[json.loads(next(f)) for _ in range(2)]
                assert a.pop('dose')==b.pop('dose')==dose
                if inputs is None:inputs=(a,b)
                assert inputs==(a,b)
                assert a['lesson']==json.loads(json.dumps(sample(seed,0)))
                assert b['config']==list(CONFIG) and b['worlds']==[list(w) for w in WORLDS]
                for arm in ARMS:
                    d=json.loads(next(f))
                    assert d['dose']==dose and d['rule']==arm
                    alpha=np.array(d['alpha'])
                    assert len(alpha)==4 and (alpha>0).all() and np.isfinite(alpha).all()
                    assert np.isclose(np.exp(np.log(alpha).mean()),d['frozen']['scalar'],atol=0,rtol=1e-5)
                    for common in [0,1]:
                        run=d['frozen'] if common else d
                        kl=np.array(run['kl'])
                        assert kl.shape==(4,) and (kl>=0).all() and np.isfinite(kl).all()
                        trial=score(a['test'],a['base'],run)
                        near=score(a['test'],a['base'],run,'near')
                        p=np.array(run['p'])
                        take=[i for i,r in enumerate(a['test']) if r['kind']=='transfer']
                        mass=p[:,take].reshape(4,-1,3,2,2).sum(-1).mean((0,1,3))
                        assert np.isfinite(run['audit']).all() and len(run['audit'])==4
                        yield dict(model=m,seed=seed,dose=dose,arm=arm,common=common,kl=kl.mean(),
                          error=np.max(abs(kl/dose-1)),audit=np.mean(run['audit']),maxaudit=max(run['audit']),
                          mass1=mass[0],mass2=mass[1],massnew=mass[2],
                          near_joint=near['joint'],near_leak=near['leak'],**trial)
        assert json.loads(next(f))=={'complete':True} and not f.read().strip()

def contrast(lookup,model,dose,common):
    def values(rule):return [lookup[model,seed,dose,rule,common] for seed in DEVS]
    def get(rule,k):return np.array([row[k] for row in values(rule)])
    out=[]
    for arm in ARMS:
        avg={k:get(arm,k).mean() for k in values(arm)[0] if k not in ('model','dose','seed','arm','common')}
        avg['worst_error']=get(arm,'error').max()
        for k in ('leak','partner','own1','own2','joint'):
            avg['gain_'+k]=(get(arm,k)-get(CORE,k)).mean()
        out.append(dict(model=model,dose=dose,common=common,arm=arm,**avg))
    return out

if __name__=='__main__':
    folder=Path(sys.argv[1])
    models=sys.argv[2] if len(sys.argv)>2 else 'HR'
    rows=[r for m in models for r in read(folder/(m+'.dose.txt'),m)]
    lookup={tuple(r[k] for k in ('model','seed','dose','arm','common')):r for r in rows}
    assert len(lookup)==len(rows)
    write(rows,folder/'dose-lessons.csv')
    means=[]
    print('model dose shared_rate | leak partner own1 own2 joint facts math | leak gain over full Gaussian units shuffle | largest matched KL error')
    for m in models:
        for dose in DOSES:
            for shared in (0,1):
                group=contrast(lookup,m,dose,shared)
                means.extend(group)
                full,ordinary,rule,noise,units,shuf=group
                print(m,dose,shared,' '.join(f"{rule[k]:.3f}" for k in
                  ['leak','partner','own1','own2','joint','recall','arithmetic']),
                  ' '.join(f"{r['gain_leak']:.3f}" for r in [full,noise,units,shuf]),
                  f"{max(r['worst_error'] for r in group):.3f}")
    write(means,folder/'dose-means.csv')

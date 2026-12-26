"""Paired audit of the same transfer test under changed exposure conditions."""
from pathlib import Path
from files import open_log
from collections import defaultdict
import numpy as np
import sys,json
from generalize import conditions,DEVS,TARGET
from record import sample,WORLDS
from twins import twin_lesson
from score_learning import score,write

def records(file,m,study):
    with open_log(file) as f:
        assert json.loads(next(f))['model']==m
        tests={}
        for seed in DEVS:
            for config,schedule,material,style,rules in conditions(study):
                a,b=[json.loads(next(f)) for _ in range(2)]
                setup=dict(study=study,schedule=schedule,material=material,style=style,seed=seed,config=list(config))
                assert setup==a['setting']==b['setting']
                lesson=(sample if material=='distinct' else twin_lesson)(seed,0)
                assert a['lesson']==json.loads(json.dumps(lesson))
                key=(seed,material,style)
                assert tests.setdefault(key,a['test'])==a['test']
                assert b['config']==list(config) and b['worlds']==[list(w) for w in WORLDS]
                assert len(a['train'])==len(b['teacher_gap'])==(72 if schedule=='mix' else 24)
                assert not {r['text'] for r in a['test']}&{r['text'] for r in a['train']}
                for rule in rules:
                    d=json.loads(next(f))
                    assert d['setting']==setup and d['rule']==rule
                    assert np.isfinite(d['alpha']).all() and len(d['alpha'])==4
                    assert np.isclose(np.exp(np.log(d['alpha']).mean()),d['frozen']['scalar'],atol=0,rtol=1e-5)
                    for common in (0,1):
                        run=d['frozen'] if common else d
                        kl=np.array(run['kl'])
                        assert kl.shape==(4,) and (kl>=0).all() and np.isfinite(kl).all()
                        assert np.isfinite(run['audit']).all() and len(run['audit'])==4
                        trial=score(a['test'],a['base'],run)
                        near=score(a['test'],a['base'],run,'near')
                        opened=score(a['test'],a['base'],run,'open')
                        yield dict(model=m,study=study,seed=seed,band=config[0],schedule=schedule,
                            material=material,style=style,rule=rule,common=common,
                            kl=kl.mean(),error=np.max(abs(np.array(d['kl'])/TARGET-1)),audit=np.mean(run['audit']),
                            near_joint=near['joint'],near_leak=near['leak'],open_joint=opened['joint'],
                            open_acc=opened['acc'],open_mass=opened['mass'],**trial)
        assert json.loads(next(f))=={'complete':True} and not f.read().strip()

def means(rows):
    index=defaultdict(list)
    fields='model study band schedule material style common rule'.split()
    for r in rows:index[tuple(r[k] for k in fields)].append(r)
    for key,group in index.items():
        base=index[(*key[:-1],'full')]
        assert [r['seed'] for r in group]==[r['seed'] for r in base]==list(DEVS)
        def mean(g,k):return np.mean([r[k] for r in g])
        avg={k:mean(group,k) for k in group[0] if k not in fields and k!='seed'}
        eligible=max(r['error'] for r in group+base)<=.05
        delta={f'd{k}':mean(group,k)-mean(base,k) for k in ['leak','partner','own1','own2','joint','pnew']}
        screen=eligible and delta['dleak']<=-.05 and min(delta['down1'],delta['down2'])>=-.05
        yield dict(zip(fields,key),eligible=eligible,screen=screen,**avg,**delta)

if __name__=='__main__':
    folder=Path(sys.argv[1])
    models=sys.argv[2] if len(sys.argv)>2 else 'HR'
    rows=[r for m in models for study in ['verb','twins'] for r in records(folder/(m+'.'+study+'.txt'),m,study)]
    write(rows,folder/'exposure-lessons.csv')
    table=list(means(rows))
    write(table,folder/'exposure-means.csv')
    for m in models:
        for common in (0,1):
            pick=[r for r in table if r['study']=='verb' and r['common']==common and r['band']=='late'
                  and r['model']==m and r['rule']=='ridge0.01' and r['schedule']!='mix']
            assert [r['schedule'] for r in pick]==['original','past','modal','chose']
            print(m,'common',common,'eligible',all(r['eligible'] for r in pick),'shared minus original',
                  {k:round(float(np.mean([r[k] for r in pick[1:]])-pick[0][k]),4) for k in
                   ['joint','own1','own2','leak','partner','pnew']})

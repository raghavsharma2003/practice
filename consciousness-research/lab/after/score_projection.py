"""Development only. Refuse omitted arms and compute effects from unrestricted probabilities."""
from pathlib import Path
from files import open_log
from collections import defaultdict
import sys,json
import numpy as np
from score_learning import score,write
from record import sample,WORLDS
from twins import twin_lesson

FIELDS='model dose material style schedule policy'.split()

def singles(data):
    check=data['batch']
    p=check[str([3,0,1,2])]
    assert p['top']==0 and p['maxdiff']<1e-5
    copies=[check[str([i])]['single'] for i in range(4)]
    return {k:[c[k][0] for c in copies] for k in ('p','top')}

def outcomes(test,base,run):
    result=score(test,base,run)
    take=[i for i,r in enumerate(test) if r['kind']=='transfer']
    probs=np.array(run['p'])
    assert probs.shape==(4,len(test),2) and np.isfinite(probs).all()
    mass=probs[:,take].reshape(4,-1,3,2,2).sum(-1).mean((0,1,3))
    normalized=dict(p=probs/np.maximum(1e-30,probs.sum(-1,keepdims=True)),top=run['top'])
    cond=score(test,base,normalized)
    near=score(test,base,run,'near')
    opened=score(test,base,run,'open')
    return dict(**result,mass1=mass[0],mass2=mass[1],massnew=mass[2],
                conditional=cond['leak'],conditional_partner=cond['partner'],near_joint=near['joint'],
                open_joint=opened['joint'],open_acc=opened['acc'],name_gap=result['own2']-result['pnew'])

def read(file,m):
    from projection import ARMS,CORE,CONFIG,conditions,DEVS
    with open_log(file) as f:
        meta=json.loads(next(f))
        assert meta['model']==m
        for seed in DEVS:
            tests={}
            for dose,material,style,schedule,rules in conditions():
                setup=dict(seed=seed,dose=dose,material=material,style=style,schedule=schedule)
                header,teacher=[json.loads(next(f)) for _ in range(2)]
                assert setup==header['setting']==teacher['setting']
                assert teacher['config']==list(CONFIG) and teacher['worlds']==[list(w) for w in WORLDS]
                spec=(sample if material=='distinct' else twin_lesson)(seed,0)
                assert header['lesson']==json.loads(json.dumps(spec))
                assert len(header['train'])==len(teacher['teacher_gap'])==(72 if schedule=='mix' else 24)
                assert np.isfinite(teacher['teacher_gap']).all()
                test=header['test']
                assert tests.setdefault((material,style),test)==test
                assert not {r['text'] for r in test}&{r['text'] for r in header['train']}
                for rule in rules:
                    d=json.loads(next(f))
                    assert d['setting']==setup and d['rule']==rule
                    alpha=np.array(d['alpha'])
                    assert alpha.shape==(4,) and (alpha>0).all() and np.isfinite(alpha).all()
                    assert np.isclose(np.exp(np.log(alpha).mean()),d['frozen']['scalar'],atol=0,rtol=1e-5)
                    path=np.array(d['path'])
                    assert ((path[:,0]==d['norm'])&(abs(path[:,1]-d['kl'])<1e-6)).any(0).all()
                    modes=dict(matched=d,common=d['frozen'])
                    if rules==ARMS and dose in [.003,.006] and rule in ['full',CORE]:
                        modes['single']=dict(kl=d['kl'],audit=d['audit'],**singles(d))
                    for policy,a in modes.items():
                        assert len(a['kl'])==len(a['audit'])==4 and np.isfinite(a['kl']+a['audit']).all()
                        yield dict(model=m,**setup,policy=policy,rule=rule,
                            kl=np.mean(a['kl']),err=np.max(abs(np.array(d['kl'])/dose-1)),
                            audit=np.mean(a['audit']),audit_max=max(a['audit']),
                            **outcomes(test,header['base'],a))
        assert json.loads(next(f))=={'complete':True} and not f.read().strip()

def aggregate(rows):
    from projection import CORE,DEVS
    COMPARATORS=['full',CORE+'/noise',CORE+'/units']
    groups=defaultdict(lambda:defaultdict(list))
    for r in rows:groups[tuple(r[k] for k in FIELDS)][r['rule']].append(r)
    for key,g in groups.items():
        for run in g.values():assert [r['seed'] for r in run]==list(DEVS)
        stats={rule:{k:np.mean([r[k] for r in run]) for k in run[0] if k not in FIELDS+['rule','seed']}
               for rule,run in g.items()}
        ref=stats['full']
        candidate=stats[CORE]
        controls=COMPARATORS[:1] if key[-1]=='single' else COMPARATORS
        worst=max(r['err'] for rule in [CORE]+controls for r in g[rule])
        for rule,val in stats.items():
            yield dict(zip(FIELDS,key),rule=rule,worst=worst,**val,
                leak_gain=val['leak']-candidate['leak'],partner_gain=val['partner']-candidate['partner'],
                joint_gain=candidate['joint']-val['joint'])
        if key[-1]!='matched':continue
        qualify=(worst<=.05 and candidate['joint']>ref['joint']
            and min(candidate['recall'],candidate['arithmetic'])>=-.05
            and all(candidate[v]>=max(.15,ref[v]-.05) for v in ('own1','own2'))
            and all(stats[c]['partner']>candidate['partner'] and
                    stats[c]['leak']-candidate['leak']>=(.10 if c=='full' else .05) for c in controls))
        if (key[2:5]==('distinct','personal','original')) or qualify:
            print(*key[:5],'meets dev gates',qualify,'err',round(worst,3),
                  'own1 own2 leak partner joint geo pnew',*(f'{candidate[k]:.3f}' for k in
                  ('own1','own2','leak','partner','joint','recall','pnew')),
                  'gains',*(f"{stats[c]['leak']-candidate['leak']:.3f}" for c in controls))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    models=sys.argv[2] if len(sys.argv)>2 else 'HR'
    rows=[r for m in models for r in read(folder/(m+'.projection.txt'),m)]
    table=list(aggregate(rows))
    write(rows,folder/'projection-lessons.csv')
    write(table,folder/'projection-means.csv')

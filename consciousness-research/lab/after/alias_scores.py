"""A retrieved choice must follow a directory entry under two opposed records."""
import sys,hashlib,json
from pathlib import Path
import numpy as np
from files import open_log
from score_learning import write
from record import sample

def statistics(data,test):
    by_text=np.array(data['top'])
    probs=np.array(data['p'])
    assert by_text.shape==(4,200) and probs.shape==(4,200,2)
    assert np.isfinite(probs).all() and (probs>=0).all()
    ids=np.array([r['ids'] for r in test])
    label=np.array([r['owner'] for r in test])
    lookup=np.array([r['kind']=='lookup' for r in test])
    prediction=probs.argmax(-1)
    correct=ids[np.arange(len(test)),label]
    result=dict(owner_top=(by_text[:,lookup]==correct[lookup]).mean(),
                owner_pair=(prediction[:,lookup]==label[lookup]).mean())
    for fmt in ('named','neutral'):
        # Each adjacent pair asks about the same alias under opposite mappings.
        take=np.array([i for i,r in enumerate(test) if r['kind']==fmt])
        assert len(take)==96 and np.all(label[take[::2]]!=label[take[1::2]])
        for x,y in zip(take[::2],take[1::2],strict=True):
            assert test[x]['ids']==test[y]['ids']
            assert test[x]['text'].split('Which ')[1]==test[y]['text'].split('Which ')[1]
        t=probs[1:3,take,0]-probs[1:3,take,1]
        v=(t[0]-t[1])/2
        owner=label[take]
        sign=1-2*owner
        out=dict(tracking=np.mean(sign*v),default=-v.mean(),
                 first=v[owner==0].mean(),second=-v[owner==1].mean(),
                 mass=probs[1:3,take].sum(-1).mean())
        for key,ok in [('joint',(by_text[1,take]==ids[take,owner])&
                                (by_text[2,take]==ids[take,1-owner])),
                       ('pair',(prediction[1,take]==owner)&(prediction[2,take]==1-owner))]:
            out[key]=ok.reshape(-1,2).all(-1).mean()
        result.update({fmt+'_'+k:v for k,v in out.items()})
    return result

def collect(m,folder,original,spec,sha,original_lock=Path('LOCK.json')):
    with open_log(folder/(m+'.aliases.txt')) as f, open_log(folder/(m+'.confirm.txt')) as g, \
         open_log(original/(m+'.confirm.txt')) as ref:
        mf,mg,mo=[json.loads(next(stream)) for stream in (f,g,ref)]
        assert mf==mg and mf['model']==m and mf['lock']==sha
        assert mf['calibration_and_audit']==mo['calibration_and_audit'][::-1]
        oldrules=json.loads(original_lock.read_text())['arms']
        for seed in spec['seeds']:
            for j in range(spec['count']):
                lesson=sample(seed,j,True)
                extra,main,old=[json.loads(next(stream)) for stream in (f,g,ref)]
                assert main['train']==old['train'] and main['test']==old['test']
                assert extra['lesson']==main['lesson']==old['lesson']==json.loads(json.dumps(lesson))
                assert main['teacher_gap']==old['teacher_gap']
                for rule in oldrules:assert json.loads(next(ref))['rule']==rule
                test=extra['test']
                for rule in ['explicit','baseline']+spec['arms']:
                    if rule=='baseline':d={k:[v]*4 for k,v in extra['base'].items()}
                    elif rule=='explicit':d=extra['explicit']
                    else:
                        d=json.loads(next(f))
                        matched=json.loads(next(g))
                        assert matched['rule']==d['rule']==rule and d['alpha']==matched['alpha']
                    yield dict(model=m,seed=seed,index=j,rule=rule,**statistics(d,test))
        for file in (f,g,ref):
            assert json.loads(next(file))=={'complete':True} and not file.read().strip()

def summarize(rows,spec,direct):
    n,s=spec['count'],len(spec['seeds'])
    gen=np.random.default_rng(472709)
    ix=(gen.integers(n,size=(50000,s,n))+np.arange(s)[None,:,None]*n).reshape(50000,-1)
    for model in spec['models']:
        def get(k,arm,src=rows):
            sub=[r for r in src if r['model']==model and r['rule']==arm]
            assert [(int(r['seed']),int(r['index'])) for r in sub]==[(seed,j) for seed in spec['seeds'] for j in range(n)]
            return np.array([float(r[k]) for r in sub])
        def interval(delta):
            low,high=np.quantile(delta[ix].mean(1),[.025,.975])
            return np.mean(delta),low,high
        candidate=spec['candidate']
        effect=get('joint',candidate,direct)-get('joint','full',direct)
        explicit=get('named_joint','explicit').mean()
        lookup=get('owner_pair','baseline').mean()
        print(model,'lookup',round(lookup,4),'explicit',round(explicit,4),'original direct gain',round(effect.mean(),4))
        yield dict(model=model,measure='direct_joint',condition='candidate-minus-full',
                   **dict(zip(['mean','low','high'],interval(effect))))
        for k in rows[0]:
            if k in ['seed','index','rule','model']:continue
            for arm in ['explicit','baseline']+spec['arms']+['candidate-minus-full']:
                y=get(k,arm) if arm!='candidate-minus-full' else get(k,candidate)-get(k,'full')
                mid,lo,hi=interval(y)
                if k in ['named_joint','named_tracking','named_default','neutral_joint'] and arm in [candidate,'candidate-minus-full']:
                    print(k,arm,*[round(v,4) for v in (mid,lo,hi)])
                yield dict(model=model,measure=k,condition=arm,mean=mid,low=lo,high=hi)

if __name__=='__main__':
    import csv
    folder,original,lock=map(Path,sys.argv[1:])
    raw=lock.read_bytes()
    spec=json.loads(raw)
    with (folder/'confirm-lessons.csv').open() as f:
        direct=[r for r in csv.DictReader(f) if r['policy']=='single']
    data=[r for m in spec['models'] for r in collect(m,folder,original,spec,hashlib.sha256(raw).hexdigest())]
    write(data,folder/'aliases.csv')
    write(list(summarize(data,spec,direct)),folder/'alias-intervals.csv')

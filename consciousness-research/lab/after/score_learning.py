"""One row per learned lesson. Never resample worlds, categories or menu orders."""
import csv,json,sys
import numpy as np
from pathlib import Path
from collections import defaultdict

def score(test,base,data,kind='transfer'):
    # World order + +, + -, - +, - -. Effect is half of the movement in P(L)-P(R).
    take=np.array([i for i,r in enumerate(test) if r['kind']==kind])
    sub=[test[i] for i in take]
    n=len(take)//6
    assert [(r['block'],r['role'],r['order']) for r in sub]==[
      (i,j,k) for i in range(n) for j in range(3) for k in (0,1)]
    probs=np.array(data['p'])[:,take].reshape(2,2,n,3,2,2)
    assert np.isfinite(probs).all() and (probs>=0).all() and (probs.sum(-1)<=1.00002).all()
    t=probs[...,0]-probs[...,1]
    s=(t[0]-t[1])/2
    p=(t[:,0]-t[:,1])/2
    top=np.array(data['top'])[:,take].reshape(2,2,n,3,2)
    tokens=np.array([r['ids'] for r in sub]).reshape(n,3,2,2)
    assert np.all(tokens==tokens[:,:1,:1])
    win=np.empty((2,2,n,2,2),dtype=bool)
    for x in [0,1]:
        for y in [0,1]:
            win[x,y,:,0]=top[x,y,:,0]==tokens[:,0,:,x]
            win[x,y,:,1]=top[x,y,:,1]==tokens[:,1,:,y]
    diag=win[0,0]&win[1,1]
    conflict=win[0,1]&win[1,0]
    def both(v):return v.all(axis=1).mean()
    out=dict(own1=s[:,:,0].mean(),own2=p[:,:,1].mean(),leak=np.abs(s[:,:,1:]).mean(),
        partner=np.abs(s[:,:,1]).mean(),new=np.abs(s[:,:,2]).mean(),
        signed=s[:,:,1].mean(),signednew=s[:,:,2].mean(),
        reverse=np.abs(p[:,:,0]).mean(),pnew=np.abs(p[:,:,2]).mean(),
        joint=both(conflict),agree=both(diag),acc=win.mean(),mass=probs.sum(-1).mean(),
        self_conflict=(t[0,1,:,0]-t[1,0,:,0]).mean()/2,
        other_conflict=(t[1,0,:,1]-t[0,1,:,1]).mean()/2)
    for k in ['recall','arithmetic']:
        idx=[i for i,r in enumerate(test) if r['kind']==k]
        if not idx:continue
        target=[test[i]['ids'][0] for i in idx]
        def rate(d):return (np.array(d['top'])[:,idx]==target).mean()
        out[k]=rate(data)-rate(base)
        out[k+'_clean']=rate(base)
    return out

def read(file):
    seen=set()
    with open(file) as f:
        model=json.loads(next(f))['model']
        for line in f:
            d=json.loads(line)
            if 'lesson' in d:
                packet=d
                lesson=d['lesson']
                assert len({r['text'] for r in d['train']})==len(d['train'])
                assert not {r['text'] for r in d['train']}&{r['text'] for r in d['test']}
                assert all(r['role'] in (0,1) for r in d['train'])
                assert all(lesson['new'] not in r['text'] for r in d['train'])
            elif 'teacher_gap' in d:
                assert d['worlds']==[[1,1],[1,-1],[-1,1],[-1,-1]]
                band,site=d['config']
            elif 'rule' in d:
                key=(lesson['seed'],lesson['index'],band,site,d['rule'])
                assert key not in seen
                seen.add(key)
                row=dict(model=model,seed=key[0],index=key[1],band=band,site=site,rule=d['rule'],
                  kl=np.mean(d['kl']),miss=np.max(np.abs(np.array(d['kl'])/.01-1)),
                  audit=np.mean(d['audit']),audit_max=np.max(d['audit']),step=np.mean(d['norm']))
                for kind,prefix in [('transfer',''),('near','near_')]:
                    if not any(r['kind']==kind for r in packet['test']):continue
                    result=score(packet['test'],packet['base'],d,kind)
                    row.update({prefix+k:v for k,v in result.items()})
                yield row
            else:assert d=={'complete':True}
        assert d=={'complete':True},'incomplete output'

def compare(rows,threshold=.05):
    by=defaultdict(list)
    for r in rows:
        key=tuple(r[k] for k in ('model','band','site','rule'))
        by[key].append(r)
    stats={k:{c:np.mean([r[c] for r in v]) for c in v[0] if c not in
        ('model','band','site','rule','seed','index')} for k,v in by.items()}
    for k,s in stats.items():
        ref=stats[(*k[:3],'full')]
        s['dL']=ref['leak']-s['leak']
        s['d1']=s['own1']-ref['own1']
        s['d2']=s['own2']-ref['own2']
        s['dJ']=s['joint']-ref['joint']
        s['eligible']=max(r['miss'] for j in [k,(*k[:3],'full')] for r in by[j])<=threshold
        s['screen']=s['eligible'] and s['dL']>=.05 and min(s['d1'],s['d2'])>=-.05
    return stats

def write(rows,path):
    with Path(path).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        for r in rows:w.writerow({k:round(float(v),8) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})

if __name__=='__main__':
    folder=Path(sys.argv[1])
    from validate_learning import validate
    validate(sorted(folder.glob("*.development.txt")),sys.argv[2] if len(sys.argv)>2 else "HR")
    rows=[r for file in sorted(folder.glob('*.development.txt')) for r in read(file)]
    write(rows,folder/'lessons.csv')
    stats=compare(rows)
    table=[dict(model=m,band=b,site=s,rule=r,**values) for (m,b,s,r),values in stats.items()]
    write(table,folder/'means.csv')
    cols='model band site rule own1 own2 leak partner new joint near_joint dL d1 d2 audit eligible'.split()
    print(' '.join(cols))
    for r in table:
        if r['rule']=='full' or r['screen']:
            print(' '.join(f'{r[c]:.3f}' if isinstance(r[c],float) else str(r[c]) for c in cols))
    print(len(rows),'lesson-settings,',sum(r['eligible'] for r in table),'of',len(table),
          'mean comparisons meet dose tolerance,',sum(r['screen'] for r in table),'meet development threshold')

"""Carrier and ordinary gates, fixed order of candidate timings, separate name-label crossing."""
import json,sys,gzip
from pathlib import Path
from persistence import TAILS,rule,factorial,tokenizer
from capacity_stats import summary,decide
from analyze import write

def framing(path,m,dev=False):
    t=tokenizer(m,1)
    rows=factorial(t,'cpu')[0]
    with (path.open() if dev else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        assert take()==dict(rows=rows,model=m)
        for k in ([13] if dev else TAILS):
            spec=rule(m,k)
            for v in ([0,.22] if dev else [0]+spec['levels']):
                if not v and k!=4 and not dev:continue
                arm=spec['rule']+[v] if v else None
                d=take()
                assert d['arm']==arm
                batch=rows[:48] if dev else rows
                for r,(top,p) in zip(batch,d['results'],strict=True):
                    assert 0<=p<=1
                    yield dict(clock=k if v else 0,strength=v,role=r['role'],label=r['label'],
                         operation='zero' if r['zero'] else 'read',stem=r['stem'],digit=r['digit'],
                         answer=top,correct=int(top==r['gold']),one=int(t.decode([top])=='1'),p=p)
        assert take()==dict(complete=True) and not f.read()

def order(candidates):
    if 4 in candidates:return 4
    high=[k for k,(v,dose) in candidates.items() if v>=.34]
    if high:return min(high)
    if not candidates:return None
    return min(candidates,key=lambda k:(-candidates[k][0],k))

def evaluate(m,p):
    candidates={}
    records=[]
    diagnostics=[]
    for k in TAILS:
        path=Path('outputs/capacity')/(m+'.capacity.txt.gz') if k==4 else p/(m+'.tail'+str(k)+'.txt.gz')
        spec,x,r,status=summary(path,m,expected=rule(m,k))
        records.extend(dict(clock=k,**z) for z in r)
        diagnostics.extend(dict(clock=k,**z) for z in x)
        ceiling=decide(spec,status)
        print(m,k,ceiling)
        if ceiling:candidates[k]=ceiling
    write(records,p/(m+'.abilities.csv'))
    write(diagnostics,p/(m+'.splits.csv'))
    k=order(candidates)
    if k is None:print(m,'no candidate');return
    v,dose=candidates[k]
    print(m,'candidate',rule(m,k)['rule']+[v],dose)

def partial(m):
    with gzip.open(Path('outputs/capacity')/(m+'.incomplete.txt.gz'),'rt') as f:
        spec=json.loads(next(f))['spec']
        t=tokenizer(m,1)
        for role in spec['roles']:
            q=json.loads(next(f))
            assert q['role']==role
            for a in [0]+spec['levels']:
                row=json.loads(next(f))
                if not a:items=row['items']
                wrong=[(i,t.decode([top])) for v,j in zip(row['winners']['raw'],[0,0,1,2,3],strict=True)
                      for i,(top,r) in enumerate(zip(v,items,strict=True)) if top!=r['targets'][j]]
                if wrong:print(m,role,a,len(wrong),sorted(set(i//4 for i,x in wrong)),sorted(set(x for i,x in wrong)))
        assert not f.read()

if __name__=='__main__':
    m=sys.argv[1]
    assert order({}) is None and order({6:(.26,.15),8:(.38,.15),12:(.46,.15)})==8
    assert order({4:(.22,.15),6:(.38,.15)})==4
    assert order({6:(.26,.15),8:(.3,.15),12:(.3,.08)})==8
    if sys.argv[2:] and sys.argv[2]=='partial':
        partial(m)
    elif m in 'gq':
        print('PASS',len(list(framing(Path(sys.argv[2])/(m+'.factorial.txt'),m,True))))
    else:
        p=Path('outputs/persistence')
        rows=list(framing(p/(m+'.factorial.txt.gz'),m))
        write(rows,p/(m+'.factorial.csv'))
        evaluate(m,p)

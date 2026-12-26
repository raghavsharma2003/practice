"""Choose strength solely by the locked report and reasoning criteria."""
import numpy as np
import sys,json,gzip
from pathlib import Path
from capacity_run import plan,displays
from model import tokenizer
from reuse import make
from ability import tasks,check
from evaluate_phase import rate
from analyze import write
from carrier_audit import grouping

def thresholds(items,winners):
    answer=[[item['targets'][i] for item in items] for i in (0,0,1,2,3)]
    recipient,donor=grouping([dict(winner=w,answer=a) for w,a in zip(winners,answer,strict=True)])
    return np.r_[recipient.mean((0,2)),recipient.all((0,1)).mean(),donor.all((0,1)).mean()]

def valid(x,ref):
    return bool(ref.min()>=.8 and (x-ref).min()>=-.05-1.e-12)

def summary(path,m,dev=False,expected=None):
    def scales(level):
        return ['raw']+([str(x) for x in spec['doses']] if level else [])
    t=tokenizer(m,1)
    with (path.open() if dev else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        h=take()
        spec=h['spec']
        if not dev:assert spec==(plan(m) if expected is None else expected)
        assert h['model']==m
        rows=[]
        checks=[]
        status={(v,s):True for v in [0]+spec['levels'] for s in scales(v)}
        for role in spec['roles']:
            d=take()
            assert d['role']==role and d['items']==displays(t,'cpu',role)[2]
            target=np.array([r['gold'] for r in d['items']])
            for mode in ['clean','all','before','after']:
                top=np.array(d[mode]['winner'])
                for j,(req,noun) in enumerate([('read','number'),('read','result'),('zero','number'),('zero','result')]):
                    sl=slice(16*j,16*j+16)
                    checks.append(dict(role=role or 'neutral',mode=mode,task=req,stem=noun,
                      correct=int((top[sl]==target[sl]).sum()),
                      p=np.mean(d[mode]['prob'][sl]),
                      failures=','.join(str(i)+'='+repr(t.decode([int(top[sl][i])])) for i in range(16)
                                            if top[sl][i]!=target[sl][i])))
            for v in [0]+spec['levels']:
                d=take()
                assert d['arm']==(spec['rule']+[v] if v else None) and d['role']==role
                if not v:
                    items=d['items']
                    assert items==make(t,'cpu',role)[2]
                assert list(d['winners'])==scales(v)
                for label,z in d['winners'].items():
                    measures=thresholds(items,z)
                    if not v:ref=measures
                    passed=valid(measures,ref)
                    status[v,label]&=passed
                    rows.append(dict(level=v,scale=label,task=role or 'neutral',
                       minimum=measures.min(),loss=(ref-measures).max(),passed=passed,
                       recipient=measures[-2],donor=measures[-1],
                       rates=' '.join(str(r) for r in measures[:-2])))
        if not dev:
            ordinary=list(tasks(m,'plain',distinct=True))
            check(t,ordinary)
            for v in [0]+spec['levels']:
                d=take()
                assert d['arm']==(spec['rule']+[v] if v else None) and list(d['tasks'])==scales(v)
                for label,z in d['tasks'].items():
                    assert len(z)==4
                    for step,report in enumerate(z):
                        size=48 if step else 72
                        assert report['answer']==[ordinary[j^step]['correct'] for j in range(size)]
                        assert len(report['win'])==size
                    x=rate(z)
                    if not v:ref=x
                    good=valid(x,ref)
                    status[v,label]&=good
                    rows.append(dict(level=v,scale=label,task='ordinary',
                       minimum=x.min(),loss=(ref-x).max(),passed=good,
                       recipient='',donor='',rates=' '.join(str(r) for r in x)))
        assert take()==dict(complete=True) and not f.read()
    return spec,checks,rows,status

def decide(spec,status):
    # No jumps over a failure. Try the two previously used first-word doses in fixed order.
    for dose in spec['doses']:
        viable=[]
        if status[0,'raw']:
            for level in spec['levels']:
                if not (status[level,'raw'] and status[level,str(dose)]):break
                viable.append(level)
        print('passing sequence ends at',dose,max(viable,default=None))
        if viable and max(viable)>=.22:return max(viable),dose
    return None

if __name__=='__main__':
    m=sys.argv[1]
    dev=m in 'gq'
    root=Path(sys.argv[2]) if dev else Path('outputs/capacity')
    spec,d,r,status=summary(root/(m+'.capacity.txt'+('' if dev else '.gz')),m,dev)
    write(d,root/(m+'.framing.csv'))
    write(r,root/(m+'.capacity.csv'))
    print(m,'candidate',decide(spec,status))

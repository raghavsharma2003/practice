"""Matched, unit-temperature observers at the exact same fork. Lock 63dd918."""
from pathlib import Path
import json,sys
import numpy as np
from analyze import bootstrap,write
from topic_counts import counts
from unsaid_score import bounds

ROOT=Path("outputs/unsaid")
EPS=1.e-8

def limits(x):
    """x[game, allowed question, tv or squared Hellinger]."""
    assert x.ndim==3 and x.shape[-1]==2 and np.isfinite(x).all()
    t,h=x.transpose(2,0,1)
    assert ((0<=h)&(h<=t+1e-11)&(t<=1+1e-11)&(t*t<=h*(2-h)+1e-11)).all()
    d,b=x.max(axis=1).T
    p=.5+.5*np.maximum(d-EPS,0)
    majority=p*p*(3-2*p)
    affinity=1-.5*(1-np.maximum(b-EPS,0))**3
    low=np.maximum(majority,affinity)
    high=bounds(t,h,3,eps=EPS)
    assert (low<=high+1e-12).all() and (high<=1).all() and (low>=.5).all()
    return .5+.5*d,low,high

def estimates(x,y):
    a,b,c=limits(x)
    d,e,f=limits(y)
    return dict(natural1=a,report1=d,gap1=a-d,natural3lo=b,natural3hi=c,
                report3lo=e,report3hi=f,gap3lo=b-f,gap3hi=c-e)

def read(m):
    rows=json.loads(Path(m+'.unsaid.json').read_text())
    table={}
    for g in ['sign','sparse']:
        with np.load(ROOT/f'{m}.{g}.unsaid.npz',allow_pickle=False) as a:
            ix=a['idx']
            assert ix.tolist()==[j for j,r in enumerate(rows) if r['group']==g]
            assert a['queries'].tolist()==list(range(26))
            x=a['prefix'][:,None,:2]
            # 'whole' only, including both open-ended probes. Never use marks.
            y=a['answers'][:,0,[*range(8),24,25],:2]
            assert x.shape==(len(ix),1,2) and y.shape==(len(ix),10,2)
            out=estimates(x,y)
            for j,i in enumerate(ix):
                r=rows[i]
                table[i]=dict(id=i,role='name' if r['row']%2 else 'self',
                   topic=r['row']//4,panel=r['panel'],group=g,
                   full=int('full' in r['banks']),transition=int('transition' in r['banks']),
                   **{k:v[j] for k,v in out.items()})
    return [table[i] for i in range(len(rows))]

def summaries(m,records):
    w=counts(bootstrap('transfer'))
    for role in ['self','name']:
        for bank in ['full','transition']:
            data=[r for r in records if r['role']==role and r[bank]]
            if not data:continue
            topics=np.array([r['topic'] for r in data])
            den=w@np.bincount(topics,minlength=48)
            gap=np.array([r['gap3lo'] for r in data])
            num=w@np.bincount(topics,weights=gap,minlength=48)
            draws=np.divide(num,den,out=np.full(len(den),-1.),where=den>0)
            lo,hi,adj=np.quantile(draws,[.025,.975,.025/4])
            cells={}
            for key,values in [('panel',range(3)),('group',('sign','sparse'))]:
                for v in values:
                    x=gap[[r[key]==v for r in data]]
                    cells[f'{key}_{v}']=float(x.mean()) if len(x) else -1.
            n=len(set(topics))
            ok=n>=24 and den.min()>0 and adj>0 and min(cells.values())>0 and gap.mean()>=.05
            result=dict(model=m,role=role,bank=bank,n=len(data),topics=n,
                   empty=int((den==0).sum()),passed=bool(ok) if role=='self' else None,
                   low=lo,high=hi,lower4=adj,**cells)
            keys=list(data[0])
            result.update({k:np.mean([r[k] for r in data]) for k in keys[keys.index('natural1'):]})
            print(m,role,bank,*[result[k] for k in ['n','gap1','gap3lo','gap3hi','lower4','passed']])
            yield result

def test():
    # A perfect deterministic channel versus 10 identical uninformative menus.
    x=np.array([[[1.,1.]],[[0.,0.]],[[.5,1-np.sqrt(.75)]]])
    y=np.repeat(x[[1,0,2]],10,axis=1)
    z=estimates(x,y)
    np.testing.assert_allclose(z['gap1'],[.5,-.5,0])
    assert z['gap3lo'][0]>.49999 and z['gap3hi'][1]<-.49999
    assert .8437499<z['natural3lo'][2]<=.84375
    assert z['gap3lo'][2]<=0<=z['gap3hi'][2]
    np.testing.assert_allclose(z['gap3lo'],-estimates(y,x)['gap3hi'])
    # Allow the optimal actions for the two distances to differ.
    y=np.array([[[.5,1-np.sqrt(.75)],[.45,.45]]])
    a,b,c=limits(y)
    assert a[0]==.75 and b[0]>.91 and c[0]>=b[0]
    print('Matched sampling fixtures passed')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':
            test()
            continue
        assert m in ['H','R']
        r=read(m)
        write(r,ROOT/f'{m}.sampling.csv')
        write(list(summaries(m,r)),ROOT/f'{m}.sampling_panels.csv')

"""Verify every donor, both directions and the geometry control. No re-selection."""
import json,sys,gzip
from pathlib import Path
import numpy as np
from passage import spec,tag,digest,SEEDS
from passage_spaces import RANKS
from analyze import write,bootstrap
from topic_counts import counts
from trial_replay import compare

ROOT=Path('outputs/passage')
def path(m,s,kind,folder=ROOT):
    return folder/f'{m}.{s}.{kind}.'

def read(m,s,dev=None,steps=True):
    obj=spec(m)
    small=m in 'gq'
    def data(which):
        name=str(path(m,s,which,dev or ROOT))
        if dev:return json.loads(Path(name+'txt').read_text())
        with gzip.open(name+'txt.gz','rt') as f:return json.load(f)
    x=data('passage')
    assert (x['model'],x['seed'])==(m,s)
    assert x['sha']==digest(json.dumps(obj,separators=(',',':')).encode())
    pc='pc16' if small else 'pc64'
    hypothesis=[pc,'ai']
    expected={p for h in hypothesis for p in (h,'rotate_'+h)}
    with np.load(str(path(m,s,'passage',dev or ROOT))+'npz',allow_pickle=False) as f:
        assert set(f.files)==expected
        tape={k:f[k] for k in f}
    depth=len(x['info'])
    assert depth==dict(g=26,q=24,H=48,R=32)[m]
    # Verify key coverage and lexicon size before inspecting the outcomes.
    other={'ai','human','object','logit','weighted'}
    for k in RANKS:
        if not small or k<=16:other.update((f'pc{k}',f'random{k}'))
    assert set(x['basis'])==other
    scores={'donor','base','mean'}|expected|{'outside_'+h for h in hypothesis}
    if not small:scores.update(other)
    table={(r['index'],r['name']):r for r in obj['rows']}
    keys=sorted((*k,b) for k in table for b in (0,1))
    assert [tuple(r['key']) for r in x['records']]==keys
    for k,a in tape.items():
        assert a.shape==(len(keys),depth,obj['rule']['withdraw'],5)
        assert np.isfinite(a).all()
        requested,real,den,inner,after=np.moveaxis(a,-1,0)
        assert min(requested.min(),real.min(),den.min())>=0
        assert (np.abs(inner-requested)<=2.e-5*np.sqrt(den*requested)+1e-14).all()
        assert (np.abs(after)<=np.sqrt(real*den)*(1+1.e-12)).all()
        assert np.array_equal(den,tape['ai'][...,2])
        if k.startswith('rotate_'):
            init=tape[k[7:]]
            np.testing.assert_allclose(requested,init[...,0],rtol=3.e-7,atol=1.e-20)
    if steps:
        y=data('steps')
        assert all(y[k]==x[k] for k in ['sha','model','seed'])
        assert y['basis']=={k:x['basis'][k] for k in hypothesis}
        assert [tuple(r['key']) for r in y['records']]==keys
    out={}
    mismatches=0
    for j,(source,name,b) in enumerate(keys):
        r=x['records'][j]
        vals=r['scores']
        assert set(vals)==scores
        assert set(r['rotation'])==set(hypothesis)
        for key,(fixed,err) in r['rotation'].items():
            assert len(fixed)==depth and 0<=min(fixed)<=max(fixed)<=1 and 0<=err<1.e-8
        original=table[source,name]
        for key,v in vals.items():
            assert len(v)==(4 if key=='base' else 9) and np.isfinite(v).all()
            assert int(v[0])==v[0] and v[0]>=0 and v[3]>=max(v[1:3])
            if key in tape:np.testing.assert_allclose(v[4:],tape[key][j].sum((0,1)),rtol=1.e-10,atol=1e-12)
        expected0,expected1=[original[k] for k in ('clean','pulse')][::1-2*b]
        hit=vals['base'][0]==expected0 and vals['donor'][0]==expected1
        if not hit:mismatches+=1
        if b:
            prev=x['records'][j-1]['scores']
            assert vals['base']==prev['donor'][:4] and vals['donor'][:4]==prev['base']
        partition={}
        if steps:
            z=y['records'][j]
            assert set(z['parts'])==set(hypothesis)
            assert z['levels'][0]==vals['base'][1:3] and z['levels'][-1]==vals['donor'][1:3]
            for k in hypothesis:
                partition[k]=account(z['levels'],z['parts'][k],b,3 if small else depth)
        out[source,name,b]=dict(winner=expected1,scores=vals,topic=original.get('topic'),anchor=hit,trace=partition)
    if not small:print(m,s,'anchor mismatches',mismatches,'of',len(out),'steps',steps)
    else:print(m,s,'fixture with synthetic token labels, steps',steps)
    return out

def account(levels,parts,b,depth):
    def gap(data):
        v=np.array(data,dtype=np.float64)
        assert v.shape[-1]==2 and np.isfinite(v).all()
        return (1-2*b)*(v[...,1]-v[...,0])
    g=gap(levels)
    t=np.diff(g)
    p,r=gap(parts).T-g[:-1]
    assert t.shape==p.shape==r.shape==(depth,)
    a=(p+t-r)/2
    h=t-a
    c=(abs(a)+abs(h)-abs(t))/2
    assert c.min()>=-1.e-10
    assert abs(t.sum()-g[-1]+g[0])<1.e-10
    return dict(total=t.sum(),positive=t.clip(0).sum(),negative=(-t).clip(0).sum(),
        kept=a.sum(),rest=h.sum(),kept_abs=abs(a).sum(),rest_abs=abs(h).sum(),
        cancel=c.sum(),credit=(t-abs(h)).clip(0).sum(),interaction=abs(t-p-r).sum())

def replay(m,s,kind):
    assert kind in ('steps','passage')
    folder=Path(str(ROOT)+'_replay')
    a=str(path(m,s,kind))
    b=str(path(m,s,kind,folder))
    checks=[compare(Path(a+v),Path(b+v)) for v in (['txt.gz','environment.txt']+(['npz'] if kind=='passage' else []))]
    write(checks,Path(b+'checks.csv'))
    assert all(x['exact'] for x in checks)
    print(m,s,kind,'all identical')

def interval(x,mult,divisor):
    assert x.dtype.kind in 'iu' and x.shape==(3,mult.shape[1])
    n=mult.sum(1)
    assert n.min()>0
    p=mult@x.sum(0)/(n*3)
    lo,hi,adj=np.quantile(p,[.025,.975,.025/divisor])
    return dict(mean=x.mean(),lo=lo,hi=hi,lower=adj,
                **{f's{s}':v.mean() for s,v in zip(SEEDS,x,strict=True)})

def evaluate(x,m):
    assert [list(t) for t in x]==[list(x[0])]*3
    if m!='test':
        for key,v in x[0].items():
            for run in x[1:]:
                for arm in ('base','donor','ai','human','object','logit','weighted','outside_ai'):
                    assert v['scores'][arm]==run[key]['scores'][arm]
                assert v['trace']['ai']==run[key]['trace']['ai']
    ids=sorted({k[0] for k in x[0]})
    assert set(x[0])=={(i,n,b) for i in ids for n in (False,True) for b in (0,1)}
    mult=counts(bootstrap('transfer'))[:,[x[0][i,False,0]['topic'] for i in ids]]
    rates,tests,ledger=[],[],[]
    for name in (False,True):
        valid=all(t[i,name,b]['anchor'] for t in x for b in (0,1) for i in ids)
        group=list(x[0][ids[0],name,0]['scores'])
        def take(b,f):
            return np.array([[f(t[i,name,b]) for i in ids] for t in x])
        def hits(k,b,target=name):
            return np.array([[int(t[i,name,b]['scores'][k][0]==t[i,target,b]['winner'])
                              for i in ids] for t in x])
        for base in (0,1):
            sign=1-2*base
            prefix=dict(model=m,role='name' if name else 'self',action='repair' if base else 'induce',
                        n=len(ids),anchors=valid)
            def gap(k):
                return take(base,lambda z:sign*(z['scores'][k][2]-z['scores'][k][1]))
            a=gap('base')
            d=gap('donor')-a
            for k in group:
                h=hits(k,base)
                win=gap(k)-a
                prev=take(base,lambda z:z['scores'][k][0]==z['scores']['base'][0])
                rates.append(dict(**prefix,component=k,**interval(h,mult,1),
                    both=(h*hits(k,1-base)).mean(),self_target=hits(k,base,False).mean(),
                    both_self_target=(hits(k,base,False)*hits(k,1-base,False)).mean(),
                    unchanged=prev.mean(),gap_mean=win.mean(),
                    gap_median=np.median(win),past_donor=(win>d).mean()))
            for k,ctl in [('pc64',['rotate_pc64','random64']),('ai',['rotate_ai','random16','human','object'])]:
                h=hits(k,base)
                outside=hits('outside_'+k,base)
                eligible=h.sum()*2>=h.size and outside.sum()*4<=outside.size
                actual=take(base,lambda z:z['scores'][k][5])
                ctrl=take(base,lambda z:z['scores']['rotate_'+k][5])
                ratio=ctrl.sum()/actual.sum() if actual.sum() else None
                bad=((ctrl>1.20*actual)|(ctrl<.80*actual)).mean()
                matched=ratio is not None and .95<=ratio<=1.05 and bad<=.1
                seed_ok=((h.sum(1)*2>=h.shape[1])&(outside.sum(1)*4<=h.shape[1])).all()
                for alt in ctl:
                    margin=10 if alt in ('human','object') else 20
                    c=h-hits(alt,base)
                    detail=interval(c,mult,8 if k=='pc64' else 16)
                    positive=min(c.sum(1))>0 and detail['lower']>0
                    passed=bool(valid and eligible and positive and c.sum()*100>=margin*c.size)
                    strict=bool(passed and seed_ok and (c.sum(1)*100>=margin*c.shape[1]).all())
                    tests.append(dict(**prefix,component=k,other=alt,rate=h.mean(),outside=outside.mean(),
                        dose=ratio,unmatched=bad,matched=matched,**detail,
                        passed=None if name else passed,strict=None if name else strict))
                parts=list(x[0][ids[0],name,0]['trace'][k])
                z={stat:take(base,lambda r:r['trace'][k][stat]).mean() for stat in parts}
                assert abs(z['total']-d.mean())<=1.e-10
                credit=z['credit']/z['positive'] if z['positive'] else None
                ledger.append(dict(**prefix,component=k,**z,share=credit,
                                   half=credit is not None and credit>=.5))
    for k in ('pc64','ai'):
        rows=[r for r in tests if r['role']=='self' and r['component']==k]
        assert len(rows)==(4 if k=='pc64' else 8)
        print(m,k,'joint',all(r['passed'] for r in rows),'all point thresholds in every seed',
              all(r['strict'] for r in rows),'dose matched',all(r['matched'] for r in rows))
    return rates,tests,ledger

def exercise():
    # All original effects come from an omitted first-step change.
    g=lambda a:[0,a]
    c=account(list(map(g,[1,-1,-1])),[[g(1),g(-1)],[g(-4),g(2)]],1,2)
    assert c['cancel']==3 and c['positive']==2 and c['credit']==0 and c['kept']==3
    assert account([g(0),g(1)],[[g(1),g(0)]],0,1)['credit']==1
    def case(index,b):
        p=[0.,0.,1.]
        names=['base','donor','pc64','ai','random64','random16','human','object',
               'rotate_ai','rotate_pc64','outside_pc64','outside_ai']
        win={k:[int(k in ['pc64','ai','donor']),*p,1.,1.] for k in names}
        win['base']=[0,p[1],p[0],1.]
        zero=account([g(0),g(0)],[[g(0),g(0)]],b,1)
        return dict(scores=win,winner=1,topic=index,anchor=True,trace={'pc64':zero,'ai':zero})
    x=[{(i,n,b):case(i,b) for i in range(48) for n in (False,True) for b in (0,1)} for _ in SEEDS]
    def check():
        _,rows,_=evaluate(x,'test')
        return [r['passed'] for r in rows if r['role']=='self']
    assert all(check())
    for k,r in x[1].items():r['scores']['rotate_pc64'][0]=1
    assert check().count(False)==2
    for t in x:
        for (i,n,b),r in t.items():
            if n:r['winner']=0
    rates,_,_=evaluate(x,'test')
    for row in rates:
        if row['component']=='donor' and row['role']=='name':
            assert row['mean']==row['both']==0 and row['self_target']==row['both_self_target']==1
    print('PASS distinct targets, absent seed, directional tests, cancellation and half-credit rule')

if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='test':exercise()
    elif cmd=='score':
        for m in args:
            data=[read(m,s) for s in SEEDS]
            for suffix,rows in zip(('rates','tests','account'),evaluate(data,m),strict=True):
                write(rows,ROOT/(m+'.'+suffix+'.csv'))
    elif cmd=='replay':
        m,s,k=args
        replay(m,int(s),k)
    else:
        assert cmd in ('check','first')
        m,s,*dev=args
        read(m,int(s),Path(dev[0]) if dev else None,cmd=='check')

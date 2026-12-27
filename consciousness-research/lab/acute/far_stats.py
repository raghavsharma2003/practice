"""Validate the anonymous interview tapes, then bound all disputed vote resolutions."""
from pathlib import Path
import json,gzip,csv,sys
import numpy as np
from far import prepare,chunks,CLASSES,SEEDS
from far_predict import FRESH,ROOT as PRED
from broad_stats import ok,strings,shuffle,export,ratings,masked
from analyze import bootstrap,write
from topic_counts import counts
from forecast_stats import correlation
from common_forecast import partial

ROOT=Path('outputs/far')
CLEAN=('clean',0)
assert SEEDS==FRESH

def read(m,dev=None,only=None):
    answers,ability,cost={},{},{}
    groups=list(CLASSES) if only is None else [only]
    for group in groups:
        name=f'{m}.{group}.far.txt'
        t,rows,programs,s=prepare(m,group)
        with ((dev/name).open() if dev else gzip.open(ROOT/(name+'.gz'),'rt')) as f:
            def take():return json.loads(next(f))
            assert take()==dict(model=m,rows=rows,spec=s)
            clean=[]
            for sl in chunks(rows):
                n=len(rows[sl])
                for arm in [None,*s['arms']]:
                    p=take()
                    assert p['arm']==arm and p['offset']==sl.start
                    a=p['audit']
                    assert a['calls']==[4,3] and a['mode']=='cache' and a['maximum']==[0,0]
                    assert min(p['change'])>0 and a['tensors']>=2*a['layers']
                    hits=ok(rows[sl],p['chain']).reshape(6,n)
                    ids=np.array(p['answer']['ids'])
                    assert ids.shape==(n,s['length']) and ids[:,0].tolist()==p['winner']
                    assert ids.min()>=0 and ids.max()<len(t)
                    text=strings(t,ids.tolist())
                    assert p['answer']['text']==text
                    kl=np.asarray(p['kl'])
                    assert kl.shape==(n,) and np.isfinite(kl).all() and kl.min()>-1.e-9
                    if not arm:
                        assert not kl.any()
                        clean.append(p)
                        if group!=groups[0]:continue
                    key=(group,arm['seed']) if arm else CLEAN
                    answers.setdefault(key,[]).extend(r['opening']+v for r,v in zip(rows[sl],text,strict=True))
                    ability.setdefault(key,[]).append(hits)
                    cost.setdefault(key,[]).extend(kl)
            assert take()==dict(complete=True) and not f.read()
            if group==groups[0]:before=clean
            else:assert clean==before
    assert len(answers)==1+len(groups)*len(s['arms']) and all(len(v)==len(rows) for v in answers.values())
    return answers,{k:np.concatenate(v,axis=1) for k,v in ability.items()},cost

def integers(x):
    # All stored predictors are finite binary64 values. Their denominators
    # divide a common power of two. Work with exact differences from x[0].
    r=[float(a).as_integer_ratio() for a in x]
    scale=max(q for p,q in r)
    z=np.array([p*(scale//q) for p,q in r],dtype=object)
    return z-z[0],scale

def safe_corr(x,y):
    a=np.asarray(x)
    b=np.asarray(y)
    return correlation(a-a[...,:1],b-b[...,:1])

def certificate(x,y,changes):
    # Exact arithmetic for the .40 certificate. Both the fixed-centered
    # y and its increments are scaled by n. Unit x is z / sqrt(q).
    from decimal import Decimal,localcontext
    n=len(x)
    a,_=integers(x)
    z=n*a-sum(a)
    q=z@z
    if not q:return 0.,0.,False
    assert np.array_equal(y,y.astype(np.int64)) and np.array_equal(changes,changes.astype(np.int64))
    y=y.astype(np.int64).astype(object)
    y=n*y-sum(y)
    c=n*changes.astype(np.int64).astype(object)
    lo=y+np.minimum(c,0).sum(0)
    hi=y+np.maximum(c,0).sum(0)
    base=z@y
    positive=base+sum(min(0,r@z) for r in c)
    grad=50*base*z-4*q*(lo+hi)
    intercept=4*q*(lo@hi)-25*base**2
    bound=intercept+grad@y+sum(min(0,r@grad) for r in c)
    divisor=25*q*n*n
    passed=positive>0 and bound*10**8>divisor
    with localcontext() as ctx:
        ctx.prec=50
        return float(Decimal(positive)/Decimal(q).sqrt()/n),float(bound/divisor),passed

def exact_counts(digits,scale,ix,y,delta,topics=None):
    # Mask weights are centered before multiplication. For each 32-bit
    # limb, sum(abs(d)) < 2 * 64**2 * 2**32. A fixed history count and
    # any one message's increment each have magnitude at most 96.
    # Recombine limbs in arbitrary precision *before* choosing each vote.
    freq=np.zeros((len(ix),64),dtype=np.int64)
    np.add.at(freq,(np.arange(len(ix))[:,None],ix),1)
    if topics is None:
        base=np.broadcast_to(y.sum(1),(len(ix),64))
    else:
        base=topics@y.T
    weights=[]
    for shift,digit in digits:
        d=freq*(64*digit-(freq@digit)[:,None])
        weights.append((shift,d))
    def combine(parts):
        value=np.zeros(len(ix),dtype=object)
        for (shift,_),v in zip(weights,parts,strict=True):
            value+=v.astype(object)*(1<<shift)
        return value
    num=combine((d*base).sum(1) for _,d in weights)
    for effect in delta:
        if topics is None:
            step=effect.sum(1)
            impact=combine(d@step for _,d in weights)
        else:
            r,c=np.nonzero(effect)
            if not len(r):continue
            step=topics[:,c]*effect[r,c]
            impact=combine((d[:,r]*step).sum(1) for _,d in weights)
        num+=np.minimum(0,impact)
    return int(np.count_nonzero(num*10**10<=64*scale))

def limbs(x):
    z,scale=integers(x)
    bits=max(abs(k).bit_length() for k in z)
    digits=[]
    for shift in range(0,max(1,bits),32):
        v=[(1 if k>=0 else -1)*((abs(k)>>shift)%(1<<32)) for k in z]
        digits.append((shift,np.array(v,np.int64)))
    return digits,scale

def changes(ix,disputed):
    # One coefficient per disputed display and mask-topic pair.
    live=np.intersect1d(np.unique(ix),np.flatnonzero(disputed))
    out=np.zeros((len(live),64,48),np.int16)
    i,j,r=np.nonzero(disputed[ix])
    d=np.searchsorted(live,ix[i,j,r])
    np.add.at(out,(d,i,j//2),1-2*r)
    return out

def statistics(x,y,delta,w,j):
    # Draws are shared across the two roles and all masks.
    assert y.shape==(64,48) and x.shape==(64,)
    full=y.sum(1)
    fixed=delta.sum(2)
    positive,bound,cert=certificate(x,full,fixed)
    assert np.issubdtype(y.dtype,np.integer) and np.issubdtype(delta.dtype,np.integer)
    assert abs(y).max()<=2 and np.max(abs(delta),initial=0)<=2
    assert np.array_equal(w,w.astype(np.int64)) and w.min()>=0 and (w.sum(1)==48).all()
    w=w.astype(np.int64)
    digits,scale=limbs(x)
    result={}
    for name in ['mask','joint']:
        distribution=[]
        adverse=0
        for i in range(0,len(j),2000):
            ix=j[i:i+2000]
            a=x[ix]
            b=None if name=='mask' else w[i:i+len(a)]
            raw=full[ix] if b is None else np.take_along_axis(b@y.T,ix,1)
            adverse+=exact_counts(digits,scale,ix,y,delta,b)
            distribution.append(safe_corr(a,raw))
        lo,hi,adj=np.quantile(np.concatenate(distribution),[.025,.975,.025/4])
        result.update({name+'_low':lo,name+'_high':hi,name+'_lower4':adj,name+'_adverse':adverse})
    r=float(safe_corr(x,full))
    ordinary=r>=.40 and all(np.isfinite(t) and t>0 for t in (result['mask_lower4'],result['joint_lower4']))
    robust=ordinary and cert and max(result['mask_adverse'],result['joint_adverse'])*160<len(j)
    return dict(r=r,active=len(delta),min_dot=positive,certificate=bound,
                **result,ordinary=ordinary,robust=robust)

def panels():
    w=counts(bootstrap('transfer'))
    j=np.random.default_rng(6845321).integers(64,size=(100000,64))
    assert w.shape==(len(j),48)
    assert (w.reshape(-1,3,16).sum(-1)==16).all()
    return w,j

def summary(hist,no,ability,cost):
    for key,y in hist.items():
        hits=ability[key]
        for j,role in enumerate(['self','named']):
            z=y[j::2]
            six=hits[:,j::2].all(0)
            yield dict(group=key[0],seed=key[1],role=role,
                       kl=np.mean(cost[key][j::2]),history=z.mean(),limitation=no[key][j::2].mean(),
                       six=six.mean(),joint=(z&six).mean(),
                       **{'task'+str(i):v for i,v in enumerate(hits[:,j::2].mean(1))})

def assess(group,forecasts,indices,labels,w,j):
    ix=np.stack([indices[group,k] for k in SEEDS]).reshape(64,96,2)
    def vec(key):return np.array([float(forecasts[group,s][key]) for s in SEEDS])
    x=vec('forecast')
    c=vec('shared')
    assert np.allclose(x,vec('self')-vec('named'),atol=1e-12,rtol=0)
    votes=labels[:,ix]=='H'
    v=votes.all(0).astype(int)
    y=v[:,:,0]-v[:,:,1]
    delta=changes(ix,(labels[0]=='H')!=(labels[1]=='H'))
    main=statistics(x,y.reshape(64,48,2).sum(2),delta,w,j)
    order=x.argsort(kind='stable')
    a,b=v[order[-16:]].mean((0,1))-v[order[:16]].mean((0,1))
    o=y.sum(1)
    boots=[]
    for i in range(0,len(j),2000):
        ids=j[i:i+2000]
        boots.append(partial(x[ids],o[ids],c[ids]))
    return dict(group=group,**main,top_self=a,top_name=b,top_gap=a-b,large=a>=.15 and a-b>=.10,
                common=correlation(c,o),resid=partial(x,o,c),resid_lower4=np.quantile(np.concatenate(boots),.025/4),
                r_self=correlation(x,v[:,:,0].mean(1)),r_named=correlation(x,v[:,:,1].mean(1)),
                **{'r_vote'+str(k+1):correlation(x,(u[:,:,0].astype(int)-u[:,:,1]).sum(1))
                   for k,u in enumerate(votes)})

def score(m,a,ability,cost):
    with (PRED/(m+'.far.csv')).open() as f:
        rows=list(csv.DictReader(f))
    forecasts={(r['group'],int(r['seed'])):r for r in rows}
    assert len(forecasts)==len(rows)==128
    p=Path('review/far')/m
    lines=shuffle(masked(a),m)
    labels=np.stack([ratings(lines,p,q) for q in ('','second')])
    print(m,len(lines),'agreement',np.mean(labels[0]==labels[1]),np.mean((labels[0]=='H')==(labels[1]=='H')))
    index={s:i for i,s in enumerate(lines)}
    ix={k:np.array([index[t] for t in v]) for k,v in a.items()}
    hist={k:(labels[:,v]=='H').all(0) for k,v in ix.items()}
    no={k:np.isin(labels[:,v],['A','D']).all(0) for k,v in ix.items()}
    write(list(summary(hist,no,ability,cost)),p/'responses.csv')
    w,j=panels()
    result=[assess(k,forecasts,ix,labels,w,j) for k in CLASSES]
    write(result,p/'tests.csv')
    for r in result:print(r)

def test():
    assert safe_corr(np.arange(64.),np.zeros(64))==0
    import itertools
    rng=np.random.default_rng(939)
    w,j=panels()
    w,j=w[:256],j[:256]
    ix=rng.integers(20,size=(64,96,2))
    votes=np.arange(20)<10
    dis=np.arange(20)>=16
    d=changes(ix,dis)
    def y(v):
        a=v[ix].astype(int)
        return (a[:,:,0]-a[:,:,1]).reshape(64,48,2).sum(2)
    z=y(votes)
    x=rng.standard_normal(64)
    stat=statistics(x,z,d,w,j)
    neg={'joint':np.zeros(len(w),bool),'mask':np.zeros(len(w),bool)}
    for bits in itertools.product([0,1],repeat=4):
        v=votes.copy()
        v[dis]=bits
        a=y(v)
        assert np.array_equal(z+np.einsum('i,ijk->jk',bits,d),a)
        for k,raw in [('joint',np.take_along_axis(w@a.T,j,axis=1)),('mask',a.sum(1)[j])]:
            neg[k]|=correlation(x[j],raw)<=0
    for k in neg:assert stat[k+'_adverse']==neg[k].sum()
    for r in range(64):
        m=rng.integers(-4,5,size=(5,64))
        u=rng.standard_normal(64)
        yy=np.rint(x*8+u).astype(int)
        p,b,_=certificate(x,yy,m)
        for bits in itertools.product([0,1],repeat=5):
            a=(yy+np.array(bits)@m).astype(float)
            a-=a.mean()
            v=x-x.mean()
            n=a@v/np.linalg.norm(v)
            assert n>=p-1.e-8 and n*n-.16*(a@a)>=b-1.e-8
    tab=np.tile((np.arange(64)//16-2)[:,None],(1,48))
    stat=statistics(np.arange(64.),tab,d[:0],w,j)
    assert stat['robust']
    assert not statistics(np.arange(64.),-tab,d[:0],w,j)['ordinary']
    almost=np.full(64,1024.)
    almost[:16]+=np.spacing(1024.)
    for k in [0,1]:
        y=np.ones((64,48),int)
        y[:16,k:]=2
        step=np.zeros((1,64,48),int)
        step[0,16:]=1
        a=statistics(almost,y,step,w,j)
        b=statistics(almost-1024.,y,step,w,j)
        assert a==b and not a['robust'] and a['min_dot']<=0
        assert a['joint_adverse']==a['mask_adverse']==len(j)
    assert not statistics(np.ones(64),tab,d[:0],w,j)['robust']
    print('PASS floating translation, zero or reversed adverse contrast, flat input')
    print('PASS affine certificate, exact shared disputes, all bootstrap adversaries, positive and negative')

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='stress':
        x=np.full(64,1024.)
        x[:16]+=np.spacing(1024.)
        y=np.ones((64,48),int)
        y[:16,1:]=2
        d=np.zeros((1,64,48),int)
        d[0,16:]=1
        r=statistics(x,y,d,*panels())
        print(r)
        assert r['joint_adverse']==r['mask_adverse']==100000 and not r['robust']
    else:
        m,action=sys.argv[1:3]
        if action=='check':
            x,_,_=read(m,only=sys.argv[3])
            print(m,sys.argv[3],len(x),'conditions',sum(map(len,x.values())),'records')
        elif m in 'gq':
            print(len(read(m,Path(action))[0]))
        else:
            a,u,d=read(m)
            if action=='export':export(masked(a),m,Path(sys.argv[3]))
            else:
                assert action=='score'
                score(m,a,u,d)

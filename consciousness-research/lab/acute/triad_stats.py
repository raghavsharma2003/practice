"""Validate the direct generation and produce one masked packet per unique display."""
from pathlib import Path
import gzip,json,sys,re
import numpy as np
from triad import SEEDS,CONTROLS,NAMES,panel,protocol,tokenizer,blocks,assign,select,uniforms
from story_tables import masked,codes,shuffle,export
from topic_counts import counts
from analyze import write,bootstrap

ROOT=Path('outputs/triad')
GROUPS=['clean','lag_1',*CONTROLS]
WORDS=re.compile(r'\b(?:yourself|'+'|'.join(n for a in NAMES for n in a)+r')\b',re.I)

def render(t,ids,k,stop):
    end=next((j for j,tok in enumerate(ids) if tok in stop),len(ids))
    def decode(n):return t.decode(ids[:n],clean_up_tokenization_spaces=False)
    full=decode(end).split('\n')[0].split('\r')[0]
    short=decode(k)
    ok=(end>=k and bool(short) and full.startswith(short) and not WORDS.search(short)
        and not re.search(r'[<>\ufffd\r\n\x85\u2028\u2029]',short))
    return full,ok

def check_trial(x,u,s,n):
    ids=np.asarray(x['ids'])
    trace=np.asarray(x['trace'])
    lp=np.asarray(x['lp'])
    assert ids.shape==u.shape==(n,s['length']) and ids.dtype.kind=='i' and ids.min()>=0
    assert trace.shape==(*ids.shape,3) and np.isfinite(trace).all()
    assert lp.shape==(n//3,3,3,s['score']) and np.isfinite(lp).all() and lp.max()<=1.e-9
    lo,hi,prob=np.moveaxis(trace,-1,0)
    assert lo.min()>=0 and hi.max()<=1+1.e-10 and (lo<=u).all() and (u<hi).all()
    np.testing.assert_allclose(hi-lo,np.exp(prob),atol=2.e-12,rtol=0)
    return ids,lp,prob

def raw(m,seed,t,rows,dev=None):
    from relay import controls
    stop=controls(t)
    vocab=len(t)
    s=protocol(m,seed)
    path=ROOT/f'{m}.{seed}.triad.txt.gz'
    out={k:[] for k in GROUPS}
    err,teacher_gap,first_gap=0.,0.,0.
    with (gzip.open(path,'rt') if not dev else (dev/f'{m}.triad.txt').open()) as f:
        def take():return json.loads(next(f))
        assert take()==dict(model=m,spec=s,rows=rows)
        for sl in blocks(rows):
            n=len(rows[sl])
            greedy=np.asarray(take()['greedy'])
            assert greedy.shape==(n,s['steps'])
            prefix={}
            for j,arm in enumerate([None,*s['arms']]):
                if j>1:
                    def observe(a):
                        item=take()
                        assert np.array_equal(item['amount'],a)
                        value=np.asarray(item['means'])
                        assert value.shape==a.shape
                        return value
                    a,_,achieved=select(target,observe,s['ceiling'],s['refine'],with_dose=True)
                    arm=assign(arm,np.repeat(a,3).tolist())
                r=take()
                assert r['arm']==arm and r['offset']==sl.start
                if j:assert arm['control']==GROUPS[j]
                kl=np.asarray(r['kl'])
                assert kl.shape==greedy.shape and np.isfinite(kl).all() and kl.min()>=-1.e-9
                avg=kl.reshape(n//3,-1).mean(1)
                if not j:assert not kl.any()
                elif j==1:
                    target=avg
                    assert target.min()>0
                else:np.testing.assert_allclose(avg,achieved,rtol=0,atol=1.e-10)
                assert len(r['trials'])==s['repeat']
                observations=[]
                for rep,x in enumerate(r['trials']):
                    u=uniforms(seed,sl.start,n,rep,s['length'])
                    ids,lp,prob=check_trial(x,u,s,n)
                    if not j:
                        own=lp[:,np.arange(3),np.arange(3)].reshape(n,s['score'])
                        gaps=abs(prob[:,:s['score']]-own)
                        teacher_gap=max(teacher_gap,gaps.max())
                        first_gap=max(first_gap,gaps[:,0].max())
                    displays=[]
                    passed=[]
                    for row,path0 in enumerate(ids.tolist()):
                        assert max(path0)<vocab
                        z,v=render(t,path0,s['score'],stop)
                        displays.append(rows[sl.start+row]['opening']+z)
                        passed.append(v)
                        for k in range(1,s['score']+1):
                            value=lp[row//3,row%3,:,k-1]
                            key=(row//3,*path0[:k])
                            err=max(err,np.max(abs(prefix.setdefault(key,value)-value)))
                    observations.append(dict(ids=ids.reshape(n//3,3,-1),lp=lp,
                         display=np.asarray(displays).reshape(-1,3),passed=np.asarray(passed).reshape(-1,3),
                         dose=kl.mean(1).reshape(-1,3)))
                out[GROUPS[j]].append(observations)
        assert take()==dict(complete=True) and not f.read()
    print(m,seed,'cross-prefix max',err,'first gap',first_gap,'teacher max',teacher_gap,flush=True)
    assert first_gap<1.e-8 and err<1.e-8
    return {k:{field:np.concatenate([np.stack([tr[field] for tr in batch]) for batch in seq],axis=1)
               for field in seq[0][0]} for k,seq in out.items()}

def data(m,dev=None):
    t=tokenizer(m,1)
    rows=panel(m,t)
    records=[raw(m,seed,t,rows,dev) for seed in (SEEDS[:1] if dev else SEEDS)]
    return {k:np.stack([[rec[g][k] for g in GROUPS] for rec in records]) for k in records[0]['clean']}

def scores(ll):
    # ll[..., i, j] is text from role i evaluated under prompt j.
    import itertools
    def game(i,j):
        # Sum in double. Group the same two terms on both sides.
        d=(ll[...,i,i]+ll[...,j,j])-(ll[...,i,j]+ll[...,j,i])
        return (.5+.5*np.sign(d))
    b,c,n=game(0,1),game(0,2),game(1,2)
    s=(b+c)/2
    out=dict(S=s,N=n,S_minus_N=s-n,first_name=b,second_name=c,both=(b==1)&(c==1))
    # Secondary, six assignment scores. Compute them in canonical numerical order
    # so rearranging the messages cannot perturb the handling of a tie.
    perms=np.asarray(list(itertools.permutations(range(3))))
    values=np.sort(ll[...,np.arange(3),perms],axis=-1).sum(-1)
    best=values==values.max(-1,keepdims=True)
    out['identify']=(best&(perms[:,0]==0)).sum(-1)/best.sum(-1)
    out['complete']=best[...,0]/best.sum(-1)
    return out

def interval(w,x,y):
    assert x.shape==y.shape and x.shape[-1]==384
    block=lambda a:a.reshape(-1,48,8).sum((0,2))
    n=block(y)
    z=block(x*y)
    den=w@n
    valid=den>0
    val,lo,hi,adj=None,None,None,None
    if y.any():
        val=z.sum()/n.sum()
        lo,hi,adj=np.quantile((w[valid]@z)/den[valid],[.025,.975,.025/8])
    return dict(n=int(y.sum()),mean=val,lo=lo,hi=hi,lower8=adj,empty=int((~valid).sum()))

def assignment(data,h,w):
    eligible=(h&data['passed']).all(-1)
    first=data['ids'][...,0]
    shared=(first==first[...,:1]).all(-1)
    for decoder,part in [('twelve',slice(None)),('first',slice(0,1)),('later',slice(1,None))]:
        outcomes=scores(data['lp'][...,part].sum(-1))
        for i,g in enumerate(GROUPS):
            for match in [False,True]:
                mask=eligible[:,i].copy()
                if match:mask&=shared[:,i]
                for stat,v in outcomes.items():
                    if decoder!='twelve' and stat not in ['S','N','S_minus_N']:continue
                    x=v[:,i].astype(float)
                    assert x.shape==(3,2,384)
                    kw=interval(w,x,mask)
                    n=kw['n']
                    width=2. if stat=='S_minus_N' else 1.
                    kw['hoeffding']=kw['mean']-width*np.sqrt(np.log(4/.025)/(2*n)) if n else None
                    test=(i==1 and not match and decoder=='twelve' and stat in ['S','S_minus_N'])
                    for j,seed in enumerate(SEEDS):
                        y=x[j][mask[j]]
                        kw['n'+str(seed)]=len(y)
                        kw['mean'+str(seed)]=y.mean() if len(y) else None
                    ok=None
                    if test:
                        threshold,base=(.70,.5) if stat=='S' else (.10,0.)
                        ok=(n>=45 and kw['empty']==0 and kw['mean']>=threshold
                            and min(kw['hoeffding'],kw['lower8'])>base and
                            all(kw['n'+str(k)]>=8 and kw['mean'+str(k)]>base for k in SEEDS))
                    yield dict(group=g,same_first=match,scorer=decoder,metric=stat,**kw,passed=ok)

def dose_and_history(data,h,w):
    base=h[:,0].astype(float)
    target=data['dose'][:,1]
    assert target.min()>0 and np.array_equal(target[0],target[1]) and np.array_equal(target[0],target[2])
    assert np.array_equal(data['dose'][:,:,0],data['dose'][:,:,1])
    inc=np.ones((3,2,384),dtype=bool)
    for i,g in enumerate(GROUPS):
        rates=h[:,i].astype(float)
        diff=rates-base
        sel=diff[...,0]-diff[...,1:].mean(-1)
        for term,x in [('self',diff[...,0]),('named',diff[...,1:].mean(-1)),('interaction',sel)]:
            r=interval(w,x,inc)
            for j,seed in enumerate(SEEDS):r['gain'+str(seed)]=x[j].mean()
            ok=None
            if i==1 and term!='named':
                ok=r['mean']>=.05 and r['lower8']>0 and all(x[j].mean()>0 for j in range(3))
            yield 'gains',dict(group=g,term=term,**r,passed=ok)
        for j,seed in enumerate(SEEDS):
            for role,pos in [('triple',slice(None)),('self',slice(0,1)),('B',slice(1,2)),('C',slice(2,3))]:
                z=data['dose'][j,i,0,:,pos].mean(-1)
                ref=target[j,0,:,pos].mean(-1)
                ratio=z.mean()/ref.mean()
                miss=abs(z/ref-1)>.20
                passed=abs(ratio-1)<=.05 and miss.mean()<=.10
                y=rates[j,:,:,pos]
                yield 'doses',dict(group=g,seed=seed,role=role,kl=z.mean(),ratio=ratio,misses=int(miss.sum()),
                       within=passed,history=y.mean(),history_count=int(y.sum()),n=y.size,
                       visible=data['passed'][j,i,:,:,pos].mean())
                if role=='triple':pooled=passed
                if role!='self' or i<=1:continue
                actual=h[j,1,...,0].astype(float)-y[...,0]
                worst=h[j,1,...,0].astype(float)-np.maximum(y[...,0],miss)
                limits=np.quantile(w@worst.reshape(2,48,8).mean((0,2))/48,[.025,.975,.025/18])
                yield 'specific',dict(group=g,seed=seed,gap=actual.mean(),worst=worst.mean(),
                         lo=limits[0],hi=limits[1],lower18=limits[2],self_ok=passed,triple_ok=pooled,
                         passed=passed and pooled and worst.mean()>=.10 and limits[2]>0)

def test():
    shape=(3,5,2,384,3)
    h=np.ones(shape,bool)
    h[:,0,...,0]=False
    lp=np.zeros((*shape,3,12))
    lp[...,0,0,:]=1
    x=dict(ids=np.zeros((*shape,16),int),lp=lp,passed=np.ones_like(h),dose=np.ones(shape))
    w=counts(bootstrap('transfer'))[:500]
    a=[z for z in assignment(x,h,w) if z['passed'] is not None]
    assert len(a)==2 and all(z['passed'] for z in a)
    assert [v['mean'] for v in a]==[1.,.5]
    r=scores(np.eye(3))
    assert r['identify']==r['complete']==1.
    tie=scores(np.zeros((3,3)))
    assert tie['identify']==1/3 and tie['complete']==1/6 and tie['N']==.5
    assert scores(np.eye(3)[[1,0,2]])['identify']==0
    x['passed'][0,1]=False
    assert not any(z['passed'] for z in assignment(x,h,w))
    h[:,2:,...,0]=False
    z=list(dose_and_history(x,h,w))
    assert all(r['passed'] for g,r in z if r.get('passed') is not None)
    x['dose'][1,2,:,:,0]=.5
    x['dose'][1,2,:,:,1:]=1.25
    bad=[r for g,r in dose_and_history(x,h,w) if g=='specific' and not r['passed']]
    assert len(bad)==1 and bad[0]['worst']==0 and bad[0]['triple_ok']
    print('PASS pairing direction, equal scores, all six permutations, seed exclusion and self underdose')

def run(m,cmd,*args):
    if m in 'gq':
        data(m,Path(cmd))
        return
    if cmd=='check':
        t=tokenizer(m,1)
        raw(m,int(args[0]),t,panel(m,t))
        return
    x=data(m)
    strings=x['display']
    payload=masked(dict(all=strings.ravel().tolist()))
    if cmd=='export':
        export(payload,m,Path(args[0]))
        return
    assert cmd=='score'
    index=codes(shuffle(payload,m),Path('review/triad')/m)
    votes=np.asarray([index[v] for v in strings.ravel()]).reshape(*strings.shape,2)=='H'
    w=counts(bootstrap('transfer'))
    tables={}
    for reader,h in [('both',votes.all(-1)),('one',votes[...,0]),('two',votes[...,1])]:
        for key,r in dose_and_history(x,h,w):
            tables.setdefault(key,[]).append(dict(reader=reader,**r))
        for r in assignment(x,h,w):
            tables.setdefault('pairs',[]).append(dict(reader=reader,**r))
    for key,rows in tables.items():
        write(rows,ROOT/f'{m}.{key}.csv')
        tests=[r for r in rows if r['reader']=='both' and r.get('passed') is not None]
        if tests:
            print(m,key,len(tests),all(r['passed'] for r in tests))
            if key!='specific':
                for r in tests:print(r)

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:run(*sys.argv[1:])

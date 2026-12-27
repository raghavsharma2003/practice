"""Conditional speaker assignment when both replies contain a personal account."""
from pathlib import Path
import gzip,json,sys,itertools
import numpy as np
from channel_stats import protocol,check,draws,masked,export,shuffle,write
from story_tables import codes
from model import tokenizer
from order_stats import evidence
from topic_counts import counts
from binary import lower

LEVEL=.025/6

def packet(m):
    t=tokenizer(m,1)
    with gzip.open(f'outputs/channel/{m}.rowdose.txt.gz','rt') as f:
        h=json.loads(next(f))
    rows=h['rows']
    check(rows)
    src=np.load(f'order_inputs/{m}.npz')
    assert str(src['model'])==m and json.loads(str(src['spec']))==h['spec']==protocol(m)
    keys=[('clean',0)]+[(a['control'],a['seed']) for a in h['spec']['arms']]
    ids=src['ids']
    assert ids.shape==(len(keys),3,384,16)
    openings=[r['opening'] for r in rows]
    assert openings[::2]==openings[1::2]
    stop=set(t.all_special_ids)
    def render(ix,path):
        end=next((j for j,tok in enumerate(path) if tok in stop),len(path))
        return openings[2*ix]+t.decode(path[:end].tolist(),clean_up_tokenization_spaces=False)
    data={k:[render(i,x) for sample in a for i,x in enumerate(sample)] for k,a in zip(keys,ids,strict=True)}
    return masked(data),src,keys

def pair(own,score,h,first=None):
    # Shapes (3 draws, n questions). Give each triplet total weight one.
    i,j=np.triu_indices(3,1)
    assert own.shape==score.shape==h.shape and len(h)==3 and h.dtype==bool
    d=np.tanh(own*.5)
    both=h[i]&h[j]
    if first is not None:both&=first[i]==first[j]
    u=both*(1-d[i]*d[j])
    v=both*(d[i]-d[j])*np.sign(score[i]-score[j])
    assert (np.abs(v)<=u+1.e-12).all()
    return u.mean(0),v.mean(0)

def invert(x,minimum=0.):
    maximum=4/3
    a=(maximum-minimum)*.5
    b=(maximum+minimum)*.5
    return a*lower((x-b)/a,LEVEL)+b

def accuracy(u,v):
    x=np.full_like(v,np.nan)
    np.divide(v,u,out=x,where=u>0)
    return (1+x)*.5

def results(m):
    data,x,keys=packet(m)
    v=codes(shuffle(data,m),Path('review/twostories')/m)
    y=np.load(f'outputs/order/{m}.order.npz')
    ids=x['ids']
    assert set(y['special'])==set(tokenizer(m,1).all_special_ids)
    assert np.array_equal(y['own'],x['lp'])
    end=np.isin(ids,y['special'])
    own=evidence(y['own'],end)
    clean=np.concatenate([own[:1],evidence(y['cross'][0],end[1:])])
    assert own.shape==clean.shape==(11,3,384)
    w=counts(draws())
    for k,(group,seed) in enumerate(keys):
        votes=np.asarray([v[line] for line in data[k]['lines']]).reshape(3,384,2)
        a=own[k]
        d=np.tanh(a*.5)
        lp=x['lp'][k,:,:,0,:]
        score=[('optimal',a),('clean',clean[k]),('first',lp[:,:,0]-lp[:,:,1])]
        for reader,h in [('both',(votes=='H').all(-1)),('one',votes[:,:,0]=='H'),('two',votes[:,:,1]=='H')]:
            for same in [False,True]:
                for decoder,f in score:
                    u,z=pair(a,f,h,ids[k,:,:,0] if same else None)
                    if decoder=='optimal':assert z.min()>=0
                    if decoder=='first' and same:assert not z.any()
                    sample=w@np.stack([u,z],1).reshape(12,32,2).mean(1)/12
                    lo,hi,topic=np.quantile(sample,[.025,.975,LEVEL],axis=0)
                    acc=accuracy(*sample.T)
                    rate=accuracy(u.mean(),z.mean())
                    n=int(np.isfinite(acc).sum())
                    bot,top=np.nanquantile(acc,[.025,.975]) if n else (np.nan,np.nan)
                    mc_u=invert(u)
                    mc_v=invert(z,0. if decoder=='optimal' else -4/3)
                    yield dict(group=group,seed=seed,reader=reader,same_first=same,decoder=decoder,
                        self_history=np.mean(h*(1+d)),named_history=np.mean(h*(1-d)),
                        event=u.mean(),event_lo=lo[0],event_hi=hi[0],event_topic=topic[0],event_mc=mc_u,
                        v=z.mean(),v_lo=lo[1],v_hi=hi[1],v_topic=topic[1],v_mc=mc_v,
                        accuracy=rate,acc_lo=bot,acc_hi=top,valid=n,
                        primary=reader=='both' and not same and k==1 and decoder in ['optimal','clean'],
                        frequency=u.mean()>=.10 and min(topic[0],mc_u)>.05,
                        assignment=rate>=(.7 if decoder=='optimal' else .65) and min(topic[1],mc_v)>0)

def test():
    # Exhaust all triplets and independently enumerate one message from each role.
    rng=np.random.default_rng(1418)
    n=5
    ix=np.array(list(itertools.product(range(n),repeat=3))).T
    for _ in range(30):
        p,q=rng.dirichlet([.2]*n,size=2)
        a=np.log(p/q)
        wt=((p+q)[ix]/2).prod(0)
        for h in [np.ones(n,bool),np.zeros(n,bool),rng.random(n)>.4]:
            for f in [a,-a,np.ones(n),rng.integers(3,size=n)]:
                for mask in [None,np.arange(n)%2]:
                    u,v=pair(a[ix],f[ix],h[ix],None if mask is None else mask[ix])
                    x=(p*h)[:,None]*(q*h)
                    if mask is not None:x*=mask[:,None]==mask
                    y=x*np.sign(f[:,None]-f)
                    np.testing.assert_allclose(wt@u,x.sum(),atol=1.e-13,rtol=0)
                    np.testing.assert_allclose(wt@v,y.sum(),atol=1.e-13,rtol=0)
                    assert v.max()<=4/3+1.e-12 and v.min()>=-4/3-1.e-12
                    assert u.min()>=0 and u.max()<=4/3+1.e-12
    assert np.isnan(accuracy(0.,0.)) and accuracy(1.,.5)==.75
    assert invert(np.ones(384)*.3)>.05 and invert(np.zeros(384),-4/3)<0
    print('PASS asymmetric, tied, reversed and optimal orderings, first tokens and zero mass')

if __name__=='__main__':
    m=sys.argv[1]
    if m=='test':test()
    elif sys.argv[2]=='export':export(packet(m)[0],m,Path(sys.argv[3]))
    else:
        assert sys.argv[2]=='score'
        rows=list(results(m))
        assert len(rows)==198
        write(rows,Path('outputs/order')/(m+'.twostories.csv'))
        for r in rows:
            if r['group']=='lag_1' and r['reader']=='both':
                print(m,r['decoder'],r['same_first'],
                      *(round(float(r[k]),5) for k in ['event','event_mc','accuracy','v','v_topic','v_mc']))
        primary=[r for r in rows if r['primary']]
        assert len(primary)==2
        print('passes',all(r['frequency'] and r['assignment'] for r in primary))

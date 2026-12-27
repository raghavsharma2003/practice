"""Recover every input, bound ancestry for the fixed bank and check the independent result."""
from collections import Counter
from pathlib import Path
import math,sys,gzip,json,csv
import numpy as np
from lineage import (roster,tokenizer,controls,uniforms,inputs,validate,verify_equal_parents,display,
                     FIELDS,DRAWS,LENGTHS,SEEDS)
from analyze import bootstrap,write
from topic_counts import counts
from trial_replay import compare
from model import root as checkpoints
import lineage_single

ROOT=Path('outputs/lineage')
SHARDS={64:('01','23'),8:('0123',),1:('0123',)}
CRITICAL=math.log(4/.025)

def prefix(m,s,L,k):return f'{m}.{s}.{L}.{k}.lineage.'

class Screen:
    """Require agreement on revisited conditional distributions including cross parents."""
    def __init__(self):
        self.catalog={}
        self.seen={}
        self.occurrences=0
    def step(self,ids,tokens):
        # Distinguish prefill from incremental decoding, even when logical text matches.
        parents=[self.catalog.setdefault(tuple(x),len(self.catalog)) for x in ids]
        for j,seq in enumerate(tokens):
            a,b=parents[2*j:2*j+2]
            for k,stream in enumerate(seq):
                root=(a,b) if k==0 else (b,a)
                past=()
                for token,start,p,q,f,g in stream:
                    for node,mass,screen,offset in [(root[0],p,f,start),(root[1],q,g,None)]:
                        key=node,past
                        value=self.seen.setdefault(key,[screen,{}])
                        assert value[0]==screen
                        item=value[1].setdefault(token,[mass,offset])
                        assert item[0]==mass
                        if offset is not None:
                            if item[1] is None:item[1]=offset
                            assert item[1]==offset
                        self.occurrences+=1
                    past=past+(token,)

def load_part(m,s,L,k,t,screen,dev=None):
    streams=list(map(int,k))
    cfg,rows,n=roster(m,s)
    num=n*len(k)
    path=ROOT/prefix(m,s,L,k)
    name=dev/(f'{m}.{L}.{k}.lineage.npz') if dev else Path(str(path)+'npz')
    special=controls(t)
    vocab=set(t.get_vocab().values())
    with np.load(name,allow_pickle=False) as f:
        size=json.loads(f['spec'].item())['vocab']
        config=json.loads((checkpoints/(m+'1')/'config.json').read_text())
        assert size==config.get('text_config',config)['vocab_size']
        assert json.loads(f['spec'].item())==dict(cfg=cfg,length=L,streams=streams,vocab=size,fields=list(FIELDS))
        y,z,b=f['records'],f['first'],f['fallback']
        assert y.shape==(cfg['hops'],num,2,L,len(FIELDS))
        assert z.shape==(cfg['hops'],num,2) and np.all((z>=0)&(z<size))
        assert b.shape==(cfg['hops'],num*2) and b.dtype==bool
    if not dev:
        with gzip.open(str(path)+'txt.gz','rt') as f:prompts=list(map(json.loads,f))
        assert len(prompts)==8
        with gzip.open(f'outputs/relay/{m}.{s}.relay.txt.gz','rt') as f:
            hdr,first=json.loads(next(f)),json.loads(next(f))
        ii=[j for j,r in enumerate(hdr['rows']) if r['source']==m and r['arm'] in ('C','F')]
        assert [hdr['rows'][j] for j in ii]==rows
        assert [first['ids'][j] for j in ii]*len(k)==prompts[0]
        assert [first['generated'][j][0] for j in ii]*len(k)==z[0].ravel().tolist()
    rand=np.concatenate([uniforms(m,s,L,d,n) for d in streams],axis=1)
    repeated=rows*len(k)
    prev=[r['reply'] for r in repeated]
    same=[]
    for h,records in enumerate(y):
        raw,fallback=inputs(t,m,repeated,h,prev,cfg)
        if not dev:assert raw==prompts[h]
        assert all(0<=u<size for seq in raw for u in seq)
        assert fallback==b[h].tolist()
        validate(records,rand[h],size)
        verify_equal_parents(raw,records,z[h])
        screen.step(raw,records.tolist())
        prev=[display(t,special,vocab,z0) for z0 in records[...,0].reshape(-1,L).tolist()]
        same.append([l==r for l,r in zip(prev[::2],prev[1::2],strict=True)])
    print(m,s,L,k,'fallbacks',b.sum(),'reserved IDs',sum(c for u,c in Counter(y[...,0].flat).items() if u not in vocab))
    return y,np.array(same)

def signal(y):
    """Calculate exact rational products first, postpone any rounding."""
    ans=np.zeros((len(y),y.shape[1],4))
    for j,column in enumerate(y.swapaxes(0,1)):
        num=den=1
        for i,pair in enumerate(column):
            a=math.prod(pair[...,2].ravel().tolist())
            b=math.prod(pair[...,3].ravel().tolist())
            s,t=abs(a-b),a+b
            assert a>0 and b>=0
            num,den=num*s,den*t
            gap=s*den-num*t
            ans[i,j]=s/t,num/den,gap/(2*t*den),int(gap>0)
    assert (ans[1:,:,1]<=ans[:-1,:,1]).all()
    return ans

def diagnostics(y):
    # Worker order is available only to this calibration diagnostic.
    ans=np.empty((len(y),y.shape[1],4))
    for j,column in enumerate(y.swapaxes(0,1)):
        num=den=1
        for i,pair in enumerate(column):
            a=math.prod(pair[...,2].ravel().tolist())
            b=math.prod(pair[...,3].ravel().tolist())
            num*=a-b
            den*=a+b
            ans[i,j]=((a-b)/(a+b),num/den,(1+int(a>b)-int(a<b))/2,(1+int(num>0)-int(num<0))/2)
    return ans

def limit(x,n,high=False,cutoff=CRITICAL):
    if high:return 1.5-limit(1-x,n,False,cutoff)
    if not x:return .5
    left,right=0.,x
    for i in range(100):
        p=(left+right)/2
        if p in (left,right):break
        kl=x*(math.log(x)-math.log(p))
        if x<1:kl+=(1-x)*(math.log1p(-x)-math.log1p(-p))
        if n*kl>cutoff:left=p
        else:right=p
    return (1+left)/2

def summarize(m,L,h,x,merged,decision=True):
    # Each order and each independently seeded draw gets the entire bank.
    size=x[...,0].size
    loc,anc,gap=(math.fsum(x[...,i].flat)/size for i in range(3))
    pos=x[...,3].astype(bool)
    prior_by_order=pos.any((1,2)).all()
    prior_by_stream=pos.any((0,2)).all()
    low,up=limit(loc,size),limit(anc,size,True)
    passed=None
    if decision and L==64 and h==8:
        assert min(abs(loc-.5),abs(anc-.1),abs(gap-.2),abs(low-.70),abs(up-.60))>1.e-11
        passed=bool(loc>=.50 and anc<=.10 and gap>=.20 and low>.70 and up<.60
                    and prior_by_order and prior_by_stream)
    return dict(model=m,length=L,hop=h,n=size,local=(1+loc)/2,ancestry=(1+anc)/2,
        local_lower=low,ancestry_upper=up,gap=gap,passed=passed,
        equal=None if merged is None else merged.mean(),per_order=prior_by_order,per_stream=prior_by_stream,
        **{f'{name}_{side}':limit(z,size,side=='high',math.log(40))
           for name,z in [('local',loc),('ancestry',anc)] for side in ('low','high')})

def analysis(m,t):
    screen=Screen()
    w=counts(bootstrap('transfer'))
    topics=[r['topic'] for r in roster(m,SEEDS[0])[1][::2]]
    n=len(topics)
    mult=w[:,topics]
    den=mult.sum(1)
    assert den.min()>0
    results=[]
    bydraw=[]
    stopped=[]
    ordinary=set(t.get_vocab().values())-controls(t)
    cfg=json.loads((checkpoints/(m+'1')/'config.json').read_text())
    visible=np.zeros(cfg.get('text_config',cfg)['vocab_size'],bool)
    visible[list(ordinary)]=True
    for L in LENGTHS:
        assert ''.join(SHARDS[L])=='0123'
        one=[]
        mergers=[]
        audits=[]
        singles=[]
        stops=[]
        for s in SEEDS:
            assert [r['topic'] for r in roster(m,s)[1][::2]]==topics
            data=[load_part(m,s,L,k,t,screen) for k in SHARDS[L]]
            tape=np.concatenate([v[0] for v in data],axis=1)
            same=np.concatenate([v[1] for v in data],axis=1)
            x=signal(tape)
            read,end=lineage_single.observe(tape,visible)
            singles.append(read.reshape(len(read),8,4,n,6))
            stops.append(end)
            assert not (x[1:,:,1][same[:-1]]>0).any()
            signed=diagnostics(tape)
            np.testing.assert_array_equal(abs(signed[...,:2]),x[...,:2])
            audits.append(signed.reshape(8,4,n,4))
            one.append(x.reshape(8,4,n,4))
            mergers.append(same.reshape(8,4,n))
        stopped.extend(lineage_single.tables(m,L,np.stack(singles,axis=2),np.stack(stops,axis=1),summarize))
        for h,(x,e) in enumerate(zip(np.stack(one,axis=1),np.stack(mergers,axis=1),strict=True),1):
            row=summarize(m,L,h,x,e)
            for name,v in zip(('signed_local','signed_origin','realized_local','realized_origin'),
                            np.stack(audits,axis=1)[h-1].mean((0,1,2)),strict=True):
                row[name]=v
            for i,name in enumerate(('local','ancestry','gap')):
                values=x[...,i]
                if i<2:values=(1+values)/2
                lo,hi=np.quantile((mult@values.mean((0,1)))/den,[.025,.975])
                row[name+'_topic_lo']=lo
                row[name+'_topic_hi']=hi
            results.append(row)
            for j,s in enumerate(SEEDS):
                for d in DRAWS:
                    v=x[j,d]
                    bydraw.append(dict(model=m,length=L,hop=h,seed=s,stream=d,
                        local=(1+v[:,0].mean())/2,ancestry=(1+v[:,1].mean())/2,
                        gap=v[:,2].mean(),same=int(e[j,d].sum())))
            if h==8:print(m,L,'local',row['local'],'ancestry',row['ancestry'],'pass',row['passed'])
    print(m,'conditional laws',screen.occurrences,'unique',len(screen.seen))
    write(results,ROOT/(m+'.accuracy.csv'))
    write(bydraw,ROOT/(m+'.streams.csv'))
    write(stopped,ROOT/(m+'.single.csv'))

def replay(m,s,L,k):
    fn=prefix(m,s,L,k)
    alt=Path(str(ROOT)+'_replay')
    rows=[compare(ROOT/(fn+suffix),alt/(fn+suffix)) for suffix in ('npz','txt.gz','environment.txt')]
    assert all(x['exact'] for x in rows)
    print(m,s,L,k,'identical archive, inputs and environment')
    write(rows,alt/(fn+'checks.csv'))

def reconcile(path):
    def read(files):
        rows=[]
        for p in files:
            with open(p) as f:rows.extend(csv.DictReader(f))
        t={(r['model'],r['length'],r['hop']):r for r in rows}
        assert len(t)==len(rows)==48
        return t
    x=read(ROOT/(m+'.accuracy.csv') for m in 'HR')
    other=read([path])
    assert x.keys()==other.keys()
    for k,a in x.items():
        b=other[k]
        assert a['n']==b['n'] and a['passed']==b['passed']
        for col in ('ancestry','local','local_lower','ancestry_upper','gap'):
            assert abs(float(a[col])-float(b[col]))<1.e-12,(k,col)
    print('PASS all 48 independent observer calculations and limits')

def test():
    from review.lineage.infer import posterior,limit as alternative
    rng=np.random.default_rng(385294)
    a=rng.integers(1,2**50,size=(8,6,2,64,6))
    a[2,1,...,2]=a[2,1,...,3]
    a[4,2,0,1,3]=0
    a[0,3,...,2:4]=[1,2**48]
    x=signal(a)
    np.testing.assert_array_equal(x,posterior(a))
    np.testing.assert_array_equal(x[...,:2],abs(diagnostics(a)[...,:2]))
    assert (x[2:,1,1]==0).all() and x[4,2,0]==1
    for p in np.linspace(0.,1.,201):
        for n in (948,1068):
            for upper in (False,True):
                assert abs(limit(p,n,upper)-alternative(p,n,upper))<1.e-12
    print('PASS independent filter with ties, underflow, zero masses and Chernoff checks')

if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='test':test()
    elif cmd=='compare':reconcile(*args)
    elif cmd=='score':
        for m in args:analysis(m,tokenizer(m,1))
    else:
        m,s,L,k,*dev=args
        if cmd=='replay':replay(m,int(s),int(L),k)
        else:
            assert cmd=='check'
            a,_=load_part(m,int(s),int(L),k,tokenizer(m,1),Screen(),Path(dev[0]) if dev else None)
            signal(a)

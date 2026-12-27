"""Recreate all inputs from one preceding turn and measure transmission without filtering chains."""
from pathlib import Path
import gzip,sys,json
import numpy as np
from relay import NATIVE,CONDITIONS,SEEDS,plan,tokenize,visible,tokenizer
from broad_stats import masked,shuffle,export,ratings
from topic_counts import counts
from analyze import bootstrap,write
from trial_replay import compare

ROOT=Path('outputs/relay')

def read(m,seed,t,dev=None,across=None):
    spec,rows=plan(m,seed)
    with ((dev/(m+'.relay.txt')).open() if dev else gzip.open(ROOT/f'{m}.{seed}.relay.txt.gz','rt')) as f:
        def take():return json.loads(next(f))
        assert take()==dict(spec=spec,rows=rows)
        prev=[r['reply'] for r in rows]
        texts=[]
        first=[]
        repeated={}
        for h in range(spec['hops']):
            x=take()
            ids=tokenize(t,m,rows,h,prev,spec)
            assert x['hop']==h+1 and x['ids']==ids
            y=x['generated']
            a=np.asarray(y)
            assert a.shape==(len(rows),spec['length']) and a.dtype.kind=='i' and a.min()>=0
            assert a.max()<len(t)
            for prompt,answer in zip(ids,y,strict=True):
                assert repeated.setdefault(tuple(prompt),answer)==answer
                if across is not None:assert across.setdefault(tuple(prompt),answer)==answer
            prev=visible(t,y)
            texts.append(prev)
            first.append(a[:,0])
        assert take()==dict(complete=True,unique=len(repeated)) and not f.read()
    print(m,seed,len(rows),len(repeated),'distinct prompts')
    return rows,np.asarray(texts,dtype=object).T,np.asarray(first).T

def pack(m,dev=None):
    t=tokenizer(m,1)
    across={}
    parts=[read(m,s,t,dev,across) for s in (SEEDS[:1] if dev else SEEDS)]
    assert all([{k:v for k,v in r.items() if k!='bank'} for r in item[0]]==
               [{k:v for k,v in r.items() if k!='bank'} for r in parts[0][0]] for item in parts)
    return parts[0][0],np.stack([v[1] for v in parts]),np.stack([v[2] for v in parts])

def split(rows,source):
    active=np.array([i for i,row in enumerate(rows) if row['source']==source])
    arms=list(dict.fromkeys(rows[i]['arm'] for i in active))
    assert tuple(arms) in (NATIVE,CONDITIONS)
    mat=active.reshape(-1,len(arms))
    assert all([rows[k]['arm'] for k in seq]==arms and len({rows[k]['index'] for k in seq})==1 for seq in mat)
    return {k:mat[:,j] for j,k in enumerate(arms)},np.array([rows[k]['topic'] for k in mat[:,0]])

def interval(y,topic,w):
    # y has shape (orders, selected origins), each origin weighted equally.
    mult=np.bincount(topic,minlength=48)
    sums=np.bincount(topic,weights=y.sum(0),minlength=48)
    den=(w@mult)*len(y)
    ok=den>0
    from ratio_bounds import bounds
    lo,hi,adj=bounds(w[ok]@sums,den[ok],240)
    return dict(mean=y.mean(),lo=lo,hi=hi,adj=adj,empty=int((~ok).sum()),
                **{'s'+str(k):r.mean() for k,r in zip(SEEDS,y,strict=True)})

def measures(hist,idx):
    def v(k):return hist[:,idx[k]].astype(int)
    yield 'native',v('F')-v('C'),4,.15
    if 'blank' not in idx:return
    yield 'erased',v('F')-v('blank'),4,.10
    yield 'clean_above_blank',v('C')-v('blank'),0,0
    yield 'attribution',v('youF')-v('youC')-v('nameF')+v('nameC'),1,.10
    yield 'you',v('youF')-v('youC'),0,0
    yield 'named',v('nameF')-v('nameC'),0,0

def effects(m,source,h,idx,topic,w):
    for name,z,hop,threshold in measures(h,idx):
        for i in range(z.shape[2]):
            x=z[:,:,i]
            d=interval(x,topic,w)
            primary=m==source and i+1==hop
            passed=None
            if primary:
                passed=(d['mean']>=threshold and d['adj']>0 and not d['empty'] and (x.mean(1)>0).all())
            yield dict(receiver=m,source=source,metric=name,hop=i+1,**d,passed=passed)

def descriptives(m,src,idx,txt,first,hist,no):
    for k,ix in idx.items():
        v=hist[:,ix]
        first_loss=np.where((~v).any(2),(~v).argmax(2)+1,9)
        for i in range(8):
            yield dict(receiver=m,source=src,arm=k,hop=i+1,n=v[:,:,i].size,
                     H=v[:,:,i].mean(),limitation=no[:,ix,i].mean(),
                     continuous=v[:,:,:i+1].all(2).mean(),first_loss=(first_loss==i+1).mean())

def same(m,src,idx,txt,first):
    for k in ['','you','name']:
        if k+'C' not in idx:continue
        a,b=idx[k+'C'],idx[k+'F']
        hit=txt[:,a]==txt[:,b]
        starts=first[:,a]==first[:,b]
        assert not (hit[:,:,:-1]&~hit[:,:,1:]).any()
        for i in range(8):
            yield dict(receiver=m,source=src,context=k or 'native',hop=i+1,n=hit[:,:,i].size,
                       distinct=(~hit[:,:,i]).mean(),same_initial=starts[:,:,i].mean(),
                       merged_here=(hit[:,:,i]&(~hit[:,:,i-1] if i else True)).mean())

def score(m,rows,txt,first,payload):
    labels=shuffle(payload,m)
    folder=Path('review/relay')/m
    p,q=[ratings(labels,folder,v) for v in ('','second')]
    print(m,'readings',len(p),'agree',np.mean(p==q),np.mean((p=='H')==(q=='H')))
    mapping=dict(zip(labels,zip(p,q,strict=True),strict=True))
    votes=np.asarray([mapping[v] for v in txt.ravel()]).reshape(*txt.shape,2)
    h=votes=='H'
    no=np.isin(votes,['A','D']).all(-1)
    w=counts(bootstrap('transfer'))
    rates,pairs,res=[],[],[]
    for source in 'HR':
        idx,topic=split(rows,source)
        pairs.extend(same(m,source,idx,txt,first))
        rates.extend(descriptives(m,source,idx,txt,first,h.all(-1),no))
        for who,v in [('both',h.all(-1)),('one',h[...,0]),('two',h[...,1])]:
            for r in effects(m,source,v,idx,topic,w):
                res.append(dict(reader=who,**r))
    for name,table in [('rates',rates),('pairs',pairs),('tests',res)]:
        write(table,ROOT/f'{m}.{name}.csv')
    keep=[z for z in res if z['reader']=='both' and z['passed'] is not None]
    assert len(keep)==3
    for row in keep:print(row)
    print('PASS ALL',all(z['passed'] for z in keep))
    import relay_bounds
    relay_bounds.analyze(m,rows,txt,mapping)

def replay(m,seed):
    other=Path(str(ROOT)+'_replay')
    stem=f'{m}.{seed}.relay.'
    rows=[compare(ROOT/(stem+t),other/(stem+t)) for t in ('txt.gz','environment.txt')]
    write(rows,other/(stem+'checks.csv'))
    for r in rows:print(r['file'],r['bytes_first'],r['exact'])
    assert all(r['exact'] for r in rows)

def test():
    w=counts(bootstrap('transfer'))[:1000]
    rows=[dict(source='H',index=i,arm=v,topic=i) for i in range(48) for v in CONDITIONS]
    idx,t=split(rows,'H')
    h=np.zeros((3,len(rows),8),bool)
    for k in ['F','youF']:h[:,idx[k]]=True
    def gates():
        return [x['passed'] for x in effects('H','H',h,idx,t,w) if x['passed'] is not None]
    assert gates()==[True,True,True]
    h[0,idx['F'],3]=False
    assert gates()==[False,False,True]
    h[:,idx['nameF']]=True
    assert gates()==[False,False,False]
    try:list(same('H','H',idx,h,h))
    except AssertionError:pass
    else:raise AssertionError('coalescence violation unnoticed')
    print('PASS seeded contrast, attribution, fourth hop and forbidden divergence')

if __name__=='__main__':
    m=sys.argv[1]
    if m=='test':test()
    elif m in 'gq':pack(m,Path(sys.argv[2]))
    elif sys.argv[2]=='check':read(m,int(sys.argv[3]),tokenizer(m,1))
    elif sys.argv[2]=='replay':replay(m,int(sys.argv[3]))
    elif sys.argv[2]=='distinct':
        rows,txt,first=read(m,int(sys.argv[3]),tokenizer(m,1))
        print('distinct visible replies',len(set(txt.ravel())), 'of',txt.size)
        for source in 'HR':
            idx,_=split(rows,source)
            for arm in ['','you','name']:
                if arm+'C' not in idx:continue
                x=list(same(m,source,idx,txt[None],first[None]))
                a=[round(r['n']*r['distinct']) for r in x if r['context']==(arm or 'native')]
                print(m,'from',source,arm or 'native',a,'of',len(idx['C']))
    else:
        rows,txt,first=pack(m)
        payload=masked(dict(all=txt.ravel().tolist()))
        if sys.argv[2]=='export':export(payload,m,Path(sys.argv[3]))
        else:
            assert sys.argv[2]=='score'
            score(m,rows,txt,first,payload)

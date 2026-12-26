"""Decompose paired dose and odds contrasts, accounting separately for the two text paths."""
from pathlib import Path
import sys
import numpy as np
from analyze import write,bootstrap
from topic_counts import counts
from interviews import questions
from physical_stats import capacity,masked,shuffle,ratings,export,evaluate
from envelope_replay import read
from envelope_stats import doses,endpoints,LAG,REF
from rowdose import digest
from yoked import plan

def reshape(v):
    # Input rows alternate S and N. Columns are own and opposite path.
    # Output columns are always S and N, even for the named role.
    x=v.reshape(-1,2,2).copy()
    x[:,1]=x[:,1,::-1].copy()
    return x

def contrasts(k,change):
    ss,sn,ns,nn=k.reshape(-1,4).T
    diag=ss-nn
    off=sn-ns
    a=(diag+off)/2
    b=(diag-off)/2
    np.testing.assert_allclose(a+b,diag,atol=1.e-10)
    s,n=(change[:,:,1]-change[:,:,0]).T
    return dict(ss=ss,sn=sn,ns=ns,nn=nn,diagonal=diag,opposite=off,speaker=a,path=b,
        interaction=ss-sn-ns+nn,self_shift=s,name_shift=n,selective=s-n)

def matrices(records,how,ids):
    field=lambda f:np.concatenate([np.stack([v[f] for v in p.get(how,p['chosen'])],axis=1) for _,p in records])
    kl,lp=field('kl'),field('lp')
    assert kl.shape==lp.shape==(len(ids),2,ids.shape[1]) and np.isfinite(kl).all() and np.isfinite(lp).all()
    assert kl.min()>=-1.e-9 and lp.max()<=1.e-9
    # Before paths diverge the conditional laws must be the same, as must
    # the log probability of every observed token up to the first difference.
    same=ids==ids[np.arange(len(ids))^1]
    shared=np.logical_and.accumulate(same,axis=1)
    prefix=np.column_stack((np.ones(len(ids),dtype=bool),shared[:,:-1]))
    for v,mask in [(kl,prefix),(lp,shared)]:
        np.testing.assert_allclose(v[:,0][mask],v[:,1][mask],atol=1.e-10,rtol=0)
    return reshape(kl.mean(2)),reshape(lp.sum(2))

def terms(records,steps):
    ids=np.concatenate([np.asarray(u) for u,_ in records[REF]])[:,:steps]
    _,base=matrices(records[REF],'chosen',ids)
    for k,obs in records.items():
        for name in ['fixed','chosen']:
            kl,lp=matrices(obs,name,ids)
            yield k,name,contrasts(kl,lp-base)

def summary(rows,records,steps):
    topics=list(dict.fromkeys(x['block'] for x in questions()))
    group=np.array([[int(x['block']==z) for z in topics] for x in rows[::2]])
    assert (group.sum(1)==1).all()
    w=counts(bootstrap())
    den=w@group.sum(0)
    keep=den>0
    for k,name,metrics in terms(records,steps):
        data=np.stack(list(metrics.values()),1)
        lo,hi,adj=np.quantile((w[keep]@(group.T@data))/den[keep,None],[.025,.975,.025/8],axis=0)
        for j,(stat,v) in enumerate(metrics.items()):
            yield dict(group=k[0],seed=k[1],setting=name,metric=stat,mean=v.mean(),
                       lo=lo[j],hi=hi[j],lower8=adj[j],empty=int((~keep).sum()))

def previous(m,rows,answers):
    old,_,out=read(Path('outputs/envelope')/(m+'.rowdose.txt.gz'))
    assert rows==old and list(answers)==list(out)
    a={k:[r['opening']+v['text'] for r,v in zip(old,values,strict=True)] for k,values in out.items()}
    assert a[REF]==answers[REF] and a[LAG]==answers[LAG]
    lines=shuffle(masked(a),m)
    root=Path('review/envelope')/m
    hist=dict(zip(lines,zip(*(ratings(lines,root,p) for p in ['','second']),strict=True),strict=True))
    new=[dict(lines=[s for s in v if s not in hist]) for v in answers.values()]
    return hist,new

def score(m,rows,a,h,k,old,new):
    folder=Path('review/yoked')/m
    target=folder/'combined'
    target.mkdir(exist_ok=True)
    unseen=shuffle(new,m)
    add=dict(zip(unseen,zip(*(ratings(unseen,folder,p) for p in ['','second']),strict=True),strict=True))
    assert not set(add)&set(old)
    codes=old|add
    print('unseen',len(add),'history disagreements',sum((x=='H')!=(y=='H') for x,y in add.values()))
    texts=shuffle(masked(a),m)
    for i,prefix in enumerate(['','second']):
        for j,ids in enumerate(np.array_split(np.arange(len(texts)),(len(texts)+999)//1000)):
            labels=''.join(codes[texts[i0]][i] for i0 in ids)
            (target/(prefix+str(j)+'.txt')).write_text(''.join(labels[q:q+10]+'\n' for q in range(0,len(labels),10)))
    write(list(evaluate(m,rows,a,h,target)),folder/'summary.csv')
    outcomes={g:v[:,::2].all(0)&np.array([codes[s]==('H','H') for s in a[g][::2]]) for g,v in h.items()}
    write(list(endpoints(rows,outcomes,k)),folder/'bounds.csv')

def test():
    x=reshape(np.array([[5,4],[1,2]]))
    assert x.tolist()==[[[5,4],[2,1]]]
    y=contrasts(x,reshape(np.array([[0,3],[1,0]])))
    assert (y['speaker'],y['path'],y['selective'])==(3,1,2)
    for k,pair in [([[2,1],[1,2]],(0,0)),([[2,2],[1,1]],(1,0)),([[2,1],[2,1]],(0,1))]:
        z=contrasts(np.array([k]),x)
        assert (z['speaker'],z['path'])==pair
    print('PASS speaker, path, interaction and log-odds contrasts')

if __name__=='__main__':
    m=sys.argv[1]
    if m=='test':test()
    elif m in 'gq':
        obs={}
        digest(Path(sys.argv[2])/(m+'.rowdose.txt'),m,dev=True,observations=obs)
        print(len(list(terms(obs,3))))
    else:
        p=Path('outputs/yoked')
        obs={}
        r,a,h,d,k=digest(p/(m+'.rowdose.txt.gz'),m,plan(m),observations=obs)
        old,new=previous(m,r,a)
        if sys.argv[2]=='export':
            write(list(doses(d,k,1.8)),p/(m+'.dose.csv'))
            write(list(capacity(h)),p/(m+'.ability.csv'))
            stats=list(summary(r,obs,8))
            write(stats,p/(m+'.paths.csv'))
            print([(x['metric'],round(x['mean'],4),round(x['lower8'],4)) for x in stats if
                  x['setting']=='fixed' and x['group']=='lag_1'])
            export(new,m,Path(sys.argv[3]))
        else:
            assert sys.argv[2]=='score'
            score(m,r,a,h,k,old,new)

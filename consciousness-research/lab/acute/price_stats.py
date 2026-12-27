"""Reconcile the one-choice tapes against the original prompts, then read the masked answers."""
import gzip,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from first_cost import DOSES,pack,path,spec,key,prepare,blocks,unique,assign
from story_tables import load,clean,pulse,labels,masked,codes,shuffle,export,strings
from analyze import bootstrap,write
from topic_counts import counts

def audit_rival(r,d):
    i,j,u,v,h,t=map(lambda k:np.array(r[k]),('winner','second','top','next','threshold','tilt'))
    assert (i!=j).all() and (u>=v).all() and (v>0).all() and (u+v<=1+1e-12).all()
    assert ((u>v)|(i<j)).all()
    bound=u*np.log(2*u/(u+v))+v*np.log(2*v/(u+v))
    assert np.max(abs(bound-h))<1.e-12
    g=np.log(u/v)
    cost=u*t+(u+v)*(np.logaddexp(0,g-t)-np.logaddexp(0,g))
    assert (t>0).all() and np.max(abs(cost-d))<1.e-9 and np.max(abs(cost-r['kl']))<1.e-9
    assert np.array_equal(r['choices'],np.where((d>h)|((d==h)&(j<i)),j,i))
    return bound

def records(f):
    for line in f:
        r=json.loads(line)
        if 'story' in r or 'cross' in r:yield r

def read(m,folder,source=None):
    answers=defaultdict(list)
    metrics=defaultdict(list)
    original=[]
    err=0.
    with ((folder/(m+'.price.txt')).open() if source else gzip.open(folder/(m+'.price.txt.gz'),'rt')) as f:
        def take():return json.loads(next(f))
        for j in range(1 if source else 2):
            inputs=pack(m,j,source)
            if not source:
                with np.load(f'price_inputs/{m}.{j}.npz') as a:
                    for k,v in inputs.items():assert np.array_equal(a[k],v)
            s=spec(m,j,source)
            assert take()==dict(model=m,half=j,spec=s,levels=list(DOSES))
            t,_,rows,_=prepare(m,s)
            original.extend(rows)
            old=path(m,j,source)
            with (old.open() if source else gzip.open(old,'rt')) as inp:
                assert json.loads(next(inp))['rows']==rows
                recorded=records(inp)
                for sl in blocks(rows):
                    batch=take()
                    ref=next(recorded)
                    n=len(rows[sl])
                    assert batch['offset']==ref['offset']==sl.start and ref['arm'] is None
                    c=ref['story']['ids']
                    r=batch['rival']
                    winner=np.asarray(r['winner'])
                    assert np.array_equal(winner,np.array(c)[:,0])
                    reports=batch['reports']
                    targets=np.outer(DOSES,reports[0]['raw'])
                    assert targets.min()>0
                    bound=audit_rival(r,targets)
                    all_paths=[(('rival',0),r)]
                    for a,(arm,z) in enumerate(zip(s['arms'],reports,strict=True),1):
                        raw=next(recorded)
                        if a>1:arm=assign(arm,inputs['amount'][a,sl].tolist())
                        assert raw['arm']==z['arm']==arm and raw['offset']==sl.start
                        assert np.array_equal(np.array(raw['story']['ids'])[:,0],z['winner'])
                        err=max(err,np.max(abs(np.array(raw['kl'])[:,0]-z['raw'])))
                        if a==1:
                            cross=next(recorded)['cross'][0]['story']['ids']
                            assert z['winner']==z['choices'][1] and z['alpha'][1]==[1.]*n
                        assert np.array(z['alpha']).min()>0
                        all_paths.append((key(arm),z))
                    assert err<=1.e-8,err
                    alternatives=[r['winner']]+[ix for _,z in all_paths for ix in z['choices']]
                    ids=batch['ids']
                    assert np.array(ids).shape==(len(ids),n,s['length'])
                    assert np.array_equal(np.array(ids)[:,:,0],unique(alternatives))
                    texts=[{} for _ in range(n)]
                    for path_ids in [c,cross,*ids]:
                        for table,x in zip(texts,path_ids,strict=True):assert table.setdefault(x[0],x)==x
                    assert ids[0]==c
                    assert all(tape[x[0]]==x for tape,x in zip(texts,cross,strict=True))
                    rendered=[{} for _ in range(n)]
                    for path_ids in ids:
                        for row,table,x,v in zip(rows[sl],rendered,path_ids,strings(t,path_ids),strict=True):
                            table[x[0]]=row['opening']+v
                    for (group,seed),z in all_paths:
                        for l,step in enumerate(DOSES):
                            x=np.asarray(z['choices'][l])
                            delta=np.abs(np.asarray(z['kl'][l])-targets[l])
                            assert delta.max()<1.e-6
                            assert np.all((x==winner)|(targets[l]+delta+1.e-10>=bound))
                            k=(group,seed,step)
                            answers[k].extend(table[i] for table,i in zip(rendered,x,strict=True))
                            magnitude=z['tilt' if group=='rival' else 'alpha'][l]
                            metrics[k].extend(zip(targets[l],delta,magnitude,x!=winner,x!=z['winner'],
                                                  x==r['second'],bound,strict=True))
                assert next(recorded,None) is None
        assert take()==dict(complete=True) and not f.read()
    print(m,'verified original winners and first costs, max error',err,'rows',len(original))
    return original,answers,metrics

def summary(answers,metrics,keep,index,baseline):
    draws=counts(bootstrap('transfer'))
    def history(lines):
        return (np.asarray([index[v] for v in lines])=='H').all(1).astype(float).reshape(-1,2)
    h={k:history(v) for k,v in answers.items()}
    c=history(baseline)
    assert len(keep)==len(c)==768
    assert not c[keep,0].any() and c[keep,1].all()
    for scope,inc in [('eligible',keep),('all',np.ones_like(keep))]:
        den=draws@inc.reshape(48,16).sum(1)
        assert den.min()>0
        for k,y in h.items():
            group,seed,dose=k
            f=h[(*pulse,dose)]
            for l,role in enumerate(['self','named']):
                x=y[:,l]
                delta=f[:,l]-x
                data=np.array(metrics[k])[l::2][inc]
                target,error,factor,switched,replaced,second,bound=data.T
                row=dict(scope=scope,group=group,seed=seed,dose=dose,role=role,n=int(inc.sum()),
                    histories=int(x[inc].sum()),mean_dose=target.mean(),min_dose=target.min(),
                    max_error=error.max(),max_relative_error=(error/target).max(),
                    units='log_odds' if group=='rival' else 'scale',median=np.median(factor),
                    over_one=(factor>1).mean(),maximum=factor.max(),change=switched.mean(),
                    changed_vs_original=replaced.mean() if group!='rival' else '',
                    second=second.mean(),median_bound=np.median(bound),
                    vs_clean=(x-c[:,l])[inc].mean(),gained=int((x>c[:,l])[inc].sum()),
                    lost=int((x<c[:,l])[inc].sum()))
                for name,v in [('rate',x),('lead',delta)]:
                    q=(draws@(v*inc).reshape(48,16).sum(1))/den
                    row[name]=v[inc].mean()
                    for suffix,p in [('lo',.025),('hi',.975),('adj_lo',.025/28),('adj_hi',1-.025/28)]:
                        row[name+'_'+suffix]=np.quantile(q,p)
                yield row

def run(m,cmd,*args):
    if cmd=='test':
        read(m,*map(Path,args))
        return
    folder=Path('outputs/price')
    rows,answers,metrics=read(m,folder)
    review=Path('review/transfer')/m
    extra={}
    r,a,_,_,_=load(m,Path('outputs/transfer'),extra)
    assert r==rows and answers[(*pulse,1.)]==extra['first']
    keep,index=labels(a,review,m,'score',None)
    lines=masked({key:[s for s in extra[key] if s not in index] for key in ['first','cache']})
    index.update(codes(shuffle(lines,m),review/'cross'))
    unseen=masked({k:[v for v in values if v not in index] for k,values in answers.items()})
    if cmd=='export':
        export(unseen,m,Path(args[0]))
        return
    assert cmd in ('ballots','score')
    new=shuffle(unseen,m)
    if new:index.update(codes(new,Path('review/price')/m))
    if cmd=='ballots':
        # For blind reconstruction, release the existing dictionary, clean and
        # reference texts and supplied opening only. Omit eligibility and outcomes.
        import json as js
        Path(args[0]).write_text(js.dumps(dict(votes=index,opening=[r['opening'] for r in rows],
                          clean=a[clean],base=a[('base',0)]),ensure_ascii=False))
        return
    table=list(summary(answers,metrics,keep,index,a[clean]))
    write(table,folder/(m+'.prices.csv'))
    primary=[x for x in table if x['role']=='self' and x['dose']==1. and x['scope']=='eligible'
             and x['group'] in ['sign_1','local_1','rival']]
    assert len(primary)==7
    for x in primary:
        print(x['group'],x['seed'],x['histories'],x['n'],
              *[round(x[n],5) for n in ['rate','rate_adj_lo','lead','lead_adj_lo']])
    print('specific',all(x['lead']>=.1 and x['lead_adj_lo']>0 for x in primary))
    for rival in [True,False]:
        print('large','runner-up' if rival else 'all sign and Gaussian',
              all(x['rate']>=.25 and x['rate_adj_lo']>.1 for x in primary if (x['group']=='rival')==rival))

if __name__=='__main__':run(*sys.argv[1:])

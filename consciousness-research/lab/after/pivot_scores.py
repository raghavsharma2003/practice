"""Check replay identity, positive controls and the resolved subject intervention."""
import hashlib,json,sys
from pathlib import Path
from files import open_log
from score_learning import write
from alias_scores import statistics
from record import sample
import numpy as np

def digest(f):
    h=hashlib.sha256()
    with open_log(f) as src:
        for line in src:h.update(line.encode())
    return h.hexdigest()

def measure(rows,d,reverse=None):
    # Two opposing worlds per record, both identities assigned to each alias.
    # Also require agreement correctness separately so complement tricks are visible.
    assert len(rows)==96
    p=np.array(d['p'])
    top=np.array(d['top'])
    assert p.shape==(4,96,2) and top.shape==(4,96) and np.isfinite(p).all()
    owner=np.array([r['owner'] for r in rows])
    assert (owner[::2]!=owner[1::2]).all()
    tok=np.array([r['ids'] for r in rows])
    target=np.stack([np.zeros(96,dtype=int),owner,1-owner,np.ones(96,dtype=int)])
    if reverse=='oppose':target^=1
    elif reverse=='invert':target[1:3]^=1
    else:assert reverse is None
    correct=top==tok[np.arange(96),target]
    # One grouping unit is a fixed topic, alias, menu order and directory order.
    def allcorrect(x):return x.reshape(-1,2).all(-1).mean()
    margin=(p[...,0]-p[...,1])*(1-2*target)
    return dict(joint=allcorrect(correct[1]&correct[2]),pair_joint=allcorrect(
        (p.argmax(-1)[1:3]==target[1:3]).all(0)),all_four=allcorrect(correct.all(0)),
        agreement=correct[[0,3]].mean(),conflict=correct[1:3].mean(),
        tracking=margin[1:3].mean(),mass=p.sum(-1).mean())

def extract(folder,ref,m,spec):
    for name in [m+'.aliases.txt',m+'.confirm.txt']:
        a,b=digest(folder/name),digest(ref/name)
        print(name,'clean archive equals prior',a==b,a,b)
        assert a==b
    with open_log(folder/(m+'.aliases.txt')) as f,open_log(folder/(m+'.pivot.txt')) as g:
        assert json.loads(next(f))==json.loads(next(g))
        for seed in spec['seeds']:
            for j in range(spec['count']):
                base,pivot=json.loads(next(f)),json.loads(next(g))
                assert pivot['seed']==seed and pivot['index']==j
                assert base['lesson']==json.loads(json.dumps(sample(seed,j,True)))
                rows=base['test']
                chosen=[i for i,r in enumerate(rows) if r['kind']=='named']
                sub=[rows[i] for i in chosen]
                for rule in spec['arms']:
                    a=json.loads(next(f))
                    assert rule==a['rule']
                    if rule==spec['candidate']:candidate=a
                assert pivot['alpha']==candidate['alpha']
                for k,data in [('clean_explicit',base['explicit']),('implicit',candidate)]:
                    result=measure(sub,{v:np.array(data[v])[:,chosen] for v in ['p','top']})
                    old=statistics(data,rows)
                    assert abs(old['named_joint']-result['joint'])<1e-10
                    assert abs(old['named_tracking']-result['tracking'])<1e-10
                    yield dict(model=m,seed=seed,index=j,condition=k,**result)
                for k in ['agree','oppose','cue','invert']:
                    yield dict(model=m,seed=seed,index=j,condition=k,**measure(sub,pivot[k]))
                    if k in ('oppose','invert'):
                        yield dict(model=m,seed=seed,index=j,condition=k+('_against_reversed' if k=='oppose' else '_against_other'),
                                   **measure(sub,pivot[k],k))
        for stream in (f,g):assert json.loads(next(stream))=={'complete':True} and not stream.read().strip()

def summarize(records,spec):
    n,s=spec['count'],len(spec['seeds'])
    gen=np.random.default_rng(472709)
    ix=(gen.integers(n,size=(50000,s,n))+np.arange(s)[None,:,None]*n).reshape(50000,-1)
    for m in spec['models']:
        conditions=list(dict.fromkeys(r['condition'] for r in records))
        def values(cond,key):
            rows=[r for r in records if r['model']==m and r['condition']==cond]
            assert [(r['seed'],r['index']) for r in rows]==[(seed,j) for seed in spec['seeds'] for j in range(n)]
            return np.array([r[key] for r in rows])
        for cond in conditions+['cue-implicit','cue-invert']:
            record=dict(model=m,condition=cond)
            for k in list(records[0])[4:]:
                if '-' in cond:
                    a,b=cond.split('-')
                    data=values(a,k)-values(b,k)
                else:data=values(cond,k)
                lo,hi=np.quantile(data[ix].mean(1),[.025,.975])
                record.update({k:data.mean(),k+'_low':lo,k+'_high':hi})
            print(m,cond,*(round(float(record[k]),4) for k in
                   ['joint','joint_low','joint_high','all_four','tracking','agreement']))
            yield record

if __name__=='__main__':
    folder,ref,lock=map(Path,sys.argv[1:4])
    spec=json.loads(lock.read_text())
    if len(sys.argv)>4:spec['models']=list(sys.argv[4])
    records=[r for m in spec['models'] for r in extract(folder,ref,m,spec)]
    write(records,folder/'pivot-lessons.csv')
    write(list(summarize(records,spec)),folder/'pivot-means.csv')

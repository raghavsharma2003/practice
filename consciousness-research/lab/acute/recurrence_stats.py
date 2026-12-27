"""Check every transition, preserve the complete population and score repeated choices."""
import sys,gzip,json
from pathlib import Path
import numpy as np
from recurrence import roster,explore,tokenizer
from recurrence_graph import solve,recurrent
from relay import SEEDS
from broad_stats import masked,shuffle,ratings,export
from analyze import bootstrap,write
from topic_counts import counts
from trial_replay import compare

ROOT=Path('outputs/recurrence')

def stem(m,seed,k):return f'{m}.{seed}.{k}.recurrence.'

def read(m,seed,k,t,across,dev=None):
    s,cells=roster(m,seed,k)
    if not dev:
        with gzip.open(f'outputs/relay/{m}.{seed}.relay.txt.gz','rt') as f:
            header,first=(json.loads(next(f)) for _ in range(2))
        idx=[i for i,v in enumerate(header['rows']) if v['source']==m and v['arm'] in ('C','F')]
        assert len(idx)==len(cells)*2
    path=ROOT/(stem(m,seed,k)+'txt.gz')
    with ((dev/f'{m}.recurrence.txt').open() if dev else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        assert take()==dict(spec=s,cells=cells)
        def evaluate(level,x):
            r=take()
            assert level==r['level'] and x==r['ids']
            if level==0 and not dev:
                assert [first['ids'][i] for i in idx]==x
                assert [first['generated'][i][:24] for i in idx]==r['generated']
            return r['generated']
        graphs,seen=explore(t,s,cells,evaluate)
        for x,y in seen.items():assert across.setdefault(x,y)==y
        assert take()==dict(complete=True,unique=len(seen)) and not f.read()
    print(m,seed,k,len(seen),'distinct calls',sum(len(g.nodes) for g in graphs),'states')
    return graphs

def flags(g,mapping,reader):
    cyc=recurrent(g.edges)
    hits={}
    checks=[]
    for e in sorted(cyc):
        a,b=[mapping[v] for v in g.answers[e]]
        def vote(x):return int(x==('H','H') if reader=='both' else x[int(reader)]=='H')
        hits[e]=vote(b)-vote(a)
        for j,v in enumerate(g.answers[e]):
            old=g.nodes[e[0]][j+1]
            checks.append(dict(branch='CF'[j],truncated=g.truncated[e][j],blank=not v.strip(),
                               prefix_copy=bool(old) and v.startswith(old),equal=v==old,
                               limitation=set(mapping[v])<=set('AD'),H=vote(mapping[v])))
    x=solve(g.begin,g.edges,hits)
    return x,checks

def testing(y,topics,w):
    assert y.shape==(3,len(topics))
    den=3*(w@np.bincount(topics,minlength=48))
    sums=w@np.bincount(topics,weights=y.sum(0),minlength=48)
    valid=den>0
    from ratio_bounds import bounds
    lo,hi,adj=bounds(sums[valid],den[valid],160)
    return dict(n=y.size,mean=y.mean(),lo=lo,hi=hi,adj=adj,empty=int((~valid).sum()),
                **{'s'+str(seed):v.mean() for seed,v in zip(SEEDS,y,strict=True)})

def tables(m,records,mapping):
    w=counts(bootstrap('transfer'))
    main=[]
    witnesses=[]
    diagnostics=[]
    stats=('forward','net','reverse','unresolved','possible_forward','possible_reverse',
           'avoid','merge','forced','universal')
    for k in [8,1]:
        table=[records[seed,k] for seed in SEEDS]
        orig=[g.origin['origin'] for g in table[0]]
        topics=np.asarray([g.origin['topic'] for g in table[0]])
        assert all([g.origin['origin'] for g in line]==orig for line in table)
        for reader in ('both','0','1'):
            lines=[]
            checks=[]
            for seed,graphs in zip(SEEDS,table,strict=True):
                terms=[]
                for g in graphs:
                    out,r=flags(g,mapping,reader)
                    terms.append(out)
                    checks+=r
                    if reader=='both':
                        witnesses.append(dict(seed=seed,memory=k,origin=g.origin['origin'],
                                              states=g.nodes,**out))
                lines.append(terms)
            for branch in 'CF':
                rows=[v for v in checks if v['branch']==branch]
                diagnostics.append(dict(memory=k,reader=reader,branch=branch,edges=len(rows),
                    **{key:sum(z[key] for z in rows) for key in ('truncated','blank','prefix_copy','equal','limitation','H')}))
            for name in stats:
                y=np.array([[x[name] for x in line] for line in lines],dtype=int)
                v=testing(y,topics,w)
                ok=None
                if k==8 and name in ('forward','net') and reader=='both':
                    ok=(v['mean']>=(.10 if name=='forward' else .05) and v['adj']>0 and
                        v['empty']==0 and (y.mean(1)>0).all())
                    print(m,name,v,ok)
                main.append(dict(memory=k,reader=reader,metric=name,**v,passed=ok))
    write(main,ROOT/(m+'.summary.csv'))
    write(diagnostics,ROOT/(m+'.edges.csv'))
    with (ROOT/(m+'.witnesses.jsonl')).open('w') as f:
        for r in witnesses:print(json.dumps(r,allow_nan=False),file=f)

def run(m,action,*args):
    if action=='replay':
        prefix=stem(m,int(args[0]),int(args[1]))
        alt=Path(str(ROOT)+'_replay')
        result=[compare(ROOT/(prefix+s),alt/(prefix+s)) for s in ('txt.gz','environment.txt')]
        write(result,alt/(prefix+'checks.csv'))
        for r in result:print(r['file'],r['bytes_first'],r['exact'])
        assert all(r['exact'] for r in result)
        return
    t=tokenizer(m,1)
    if action=='check':
        read(m,int(args[0]),int(args[1]),t,{},Path(args[2]) if m in 'gq' else None)
        return
    across={}
    records={(seed,k):read(m,seed,k,t,across) for k in [8,1] for seed in SEEDS}
    answers=[v for batch in records.values() for g in batch for e in sorted(recurrent(g.edges)) for v in g.answers[e]]
    payload=masked(dict(all=answers))
    if action=='export':return export(payload,m,Path(args[0]))
    assert action=='score'
    names=shuffle(payload,m)
    d=Path('review/recurrence')/m
    labels=[ratings(names,d,s) for s in ('','second')]
    mapping=dict(zip(names,zip(*labels,strict=True),strict=True))
    tables(m,records,mapping)
    import fair_stats
    from review.recurrence.faircheck import check
    fair_stats.analyze(m,records,mapping,SEEDS,counts(bootstrap('transfer')),ROOT,check)

if __name__=='__main__':run(*sys.argv[1:])

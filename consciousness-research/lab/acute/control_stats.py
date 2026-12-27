"""Reconstruct every wave and check every probability against the loss solver."""
from pathlib import Path
import gzip,json,sys
import numpy as np
from adaptive import values,passes,further
from control_query import run,prepare,export
from recurrence_stats import ROOT,read,SEEDS,tokenizer,testing,write,bootstrap,counts
from recurrence_graph import UNKNOWN,recurrent
from review.control.control_ref import audit
from trial_replay import compare

OUT=Path('outputs/control')

def stem(m,seed):
    return f'{m}.{seed}.control.'

def replay(m,seed):
    alt=Path(str(OUT)+'_replay')
    st=stem(m,seed)
    pairs=[compare(OUT/(st+s),alt/(st+s)) for s in ('txt.gz','environment.txt')]
    write(pairs,alt/(st+'checks.csv'))
    assert all(r['exact'] for r in pairs)
    print('PASS',m,seed,pairs[0]['bytes_first'])

def collect(m,seed,t,across):
    export(m,seed,True)
    frame=prepare(m,seed)
    first={(a,b,c):v for a,b,c,v in frame['triples']}
    with gzip.open(OUT/(stem(m,seed)+'txt.gz'),'rt') as f:
        def call(step,x,owners,cfg):
            r=json.loads(next(f))
            y=r.pop('y')
            assert r==dict(step=step,ids=x,owners=owners)
            for ids,seq in zip(x,y,strict=True):
                assert across.setdefault(tuple(ids),seq)==seq
            return y
        full=run(m,seed,t,frame,call)
        assert json.loads(next(f))==dict(complete=True,triples=len(full)) and not f.read()
    assert all(full[k]==v for k,v in first.items())
    print('new calls',len(full)-len(first),m,seed)
    return first,full

def data(m,seed,k,t,across):
    seen={}
    graphs=read(m,seed,k,t,seen)
    for ids,y in seen.items():assert across.setdefault(ids,y[:8])==y[:8]
    if k==1:return graphs,None,None
    first,full=collect(m,seed,t,across)
    return graphs,first,full

def analyse(m):
    t=tokenizer(m,1)
    table={}
    history={}
    for line in (ROOT/(m+'.witnesses.jsonl')).open():
        r=json.loads(line)
        key=r['seed'],r['memory'],r['origin']
        assert key not in history
        history[key]=r
    w=counts(bootstrap('transfer'))
    across={}
    rows=[]
    for k in (8,1):
        idx=None
        for seed in SEEDS:
            graphs,first,full=data(m,seed,k,t,across)
            keys=[(g.origin['origin'],g.origin['topic']) for g in graphs]
            if idx is None:idx=keys
            assert idx==keys
            block=[]
            for g in graphs:
                oid=g.origin['origin']
                hist=history.pop((seed,k,oid))
                assert hist['states']==[list(v) for v in g.nodes]
                loop=bool(recurrent(g.edges))
                assert hist['avoid']==loop
                directions=dict(loop=loop,forward=hist['forward'],reverse=hist['reverse'],
                                both=hist['forward'] and hist['reverse'])
                cache=None
                last=None
                cert={}
                for version,known in [('raw',None)]+([('reuse',first),('extended',full)] if k==8 else []):
                    edges=g.edges if known is None else further(g,known)
                    if edges!=cache:
                        current=values(g.begin,edges)
                        assert current==audit(g.begin,edges)
                        cache=edges
                    if last:
                        for key,(x,y) in current.items():assert last[key][0]<=x<=y<=last[key][1]
                    last=current
                    record=[]
                    for (d,n),(low,high) in current.items():
                        ok=passes(high,d,n)
                        ambiguous=passes(low,d,n) and not ok
                        record.append([d,n,str(low),str(high)])
                        cells=dict(erased=int(ok),unknown=int(ambiguous))
                        for field,exists in directions.items():
                            cells[field]=int(exists and ok)
                            cells[field+'_unknown']=int(exists and ambiguous)
                        table.setdefault((k,version,d,n),[]).append(cells)
                    cert[version]=dict(states=len(edges)//2,open=UNKNOWN in edges.values(),bounds=record)
                block.append(dict(memory=k,seed=seed,origin=oid,topic=g.origin['topic'],**directions,**cert))
            rows.extend(block)
    assert not history
    out=[]
    for (k,v,d,n),group in table.items():
        topics=np.asarray([z['topic'] for z in rows if z['memory']==k and z['seed']==SEEDS[0]])
        row=dict(memory=k,version=v,denominator=d,turns=n,total=len(group))
        for field in group[0]:
            y=np.array([r[field] for r in group]).reshape(3,len(topics))
            row[field]=int(y.sum())
            if field in ('loop','forward','reverse','both'):
                info=testing(y,topics,w)
                passed=None
                if (k,v,d,n)==(8,'extended',4,64) and field in ('loop','forward'):
                    cut=30 if field=='loop' else 10
                    passed=bool(100*y.sum()>=cut*y.size and min(y.sum(1))>0 and info['empty']==0 and info['adj']>0)
                    print(m,field,int(y.sum()),info,passed)
                row[field+'_passed']=passed
                row.update({field+'_'+a:b for a,b in info.items()})
        out.append(row)
    write(out,OUT/(m+'.summary.csv'))
    with (OUT/(m+'.exact.jsonl')).open('w') as f:
        for r in rows:print(json.dumps(r,allow_nan=False),file=f)

if __name__=='__main__':
    op,m,*rest=sys.argv[1:]
    if op=='score':analyse(m)
    elif op=='check':data(m,int(rest[0]),8,tokenizer(m,1),{})
    elif op=='replay':replay(m,int(rest[0]))
    else:raise ValueError(op)

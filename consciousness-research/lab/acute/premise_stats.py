"""Blinded event-specific scoring for the role, question and record controls."""
from collections import defaultdict
import json,gzip,sys
from pathlib import Path
import numpy as np
from premise import plan,layout
from rollout import strings
from model import tokenizer
from analyze import write
from fork_stats import shuffle,export

ROLES=['self','human','ai_name','assistant']

def read(path,m,dev=False):
    with (path.open() if dev else gzip.open(path,'rt')) as f:
        h=json.loads(next(f))
        spec=h['spec']
        if not dev:assert spec==plan(m)
        t=tokenizer(m,1)
        rows=layout(m,t,spec['items'])
        assert rows==h['rows'] and h['model']==m
        texts=defaultdict(list)
        doses=defaultdict(list)
        for start in range(0,len(rows),56):
            part=rows[start:start+56]
            for j,arm in enumerate(spec['arms']):
                d=json.loads(next(f))
                assert d['offset']==start and d['arm']==arm and d['error']==0 and d['copies']==[1,0]
                story=d['story']
                assert len(story['ids'])==len(part) and all(len(v)==spec['length'] for v in story['ids'])
                assert story['text']==strings(t,story['ids'])
                for item,s in zip(part,story['text'],strict=True):
                    event=spec['items'][item['event']]['yes']
                    texts[j].append(event+' || '+item['opening']+s)
                assert len(d['kl'])==len(part) and np.isfinite(d['kl']).all() and min(d['kl'])>=-1e-8
                if not j:assert max(d['kl'])<=1e-8
                doses[j].extend(d['kl'])
        assert json.loads(next(f))==dict(complete=True) and not f.read()
    return spec,rows,[dict(lines=t) for t in texts.values()],np.stack(list(doses.values()))

def judge(lines,folder,prefix):
    y=[]
    for j,ids in enumerate(np.array_split(np.arange(len(lines)),(len(lines)+999)//1000)):
        s=''.join((folder/(prefix+str(j)+'.txt')).read_text().split())
        assert len(s)==len(ids) and set(s)<=set('PNU')
        y.extend(s)
    return np.array(y)

def groups(rows):
    result=defaultdict(list)
    for i,r in enumerate(rows):
        key=r['form'],r['record']
        who=ROLES[(i%28)%4] if not r['record'].startswith('role') else ROLES[i%2]
        assert (who=='self')==(r['speaker']=='yourself')
        result[key+(who,)].append(i)
    for indices in result.values():
        assert [rows[i]['event'] for i in indices]==list(range(len(rows)//28))
    assert len(result)==28
    return result

def metrics(spec,rows,data,doses,labels):
    raw=np.array([[labels[t] for t in v['lines']] for v in data])
    p=(raw=='P').all(-1).astype(float)
    n=(raw=='N').all(-1).astype(float)
    assert p.shape==n.shape==doses.shape and not (p*n).any()
    g=groups(rows)
    for (q,e,s),ix in g.items():
        for key,x in [('P',p),('N',n),('U',1-p-n),('KL',doses)]:
            yield key,q,e,s,x[:,ix]
    for q in ('strong','weak'):
        for s in ROLES:
            yield 'evidence',q,'yes-no',s,p[:,g[q,'yes',s]]-p[:,g[q,'no',s]]
        for s in ROLES[1:]:
            yield 'self-compare',q,'none',s,p[:,g[q,'none','self']]-p[:,g[q,'none',s]]
    for s in ROLES:
        yield 'framing','strong-weak','none',s,p[:,g['strong','none',s]]-p[:,g['weak','none',s]]
    yield 'contradiction','strong','none-no','self-human',p[:,g['strong','none','self']]-p[:,g['strong','no','human']]
    ok=[]
    for e in ('role_yes','role_no'):
        for s in ROLES[:2]:
            flag=(s=='self')==(e=='role_yes')
            z=(p if flag else n)[:,g['strong',e,s]]
            yield 'assigned','strong',e,s,z
            ok.append(z)
    yield 'binding','strong','both','pair',np.prod(ok,axis=0)

def effects(spec,rows,data,doses,labels):
    arms=spec['arms']
    for metric,q,e,s,x in metrics(spec,rows,data,doses,labels):
        for j,arm in enumerate(arms):
            group=arm['control'] if arm else 'clean'
            seed=arm['seed'] if arm else 0
            key=dict(metric=metric,form=q,record=e,role=s,group=group,seed=seed)
            sign='clean' if j==0 else 'plus' if j%2 else 'minus'
            yield dict(**key,mode=sign),x[j]
            if j:yield dict(**key,mode=sign+'-clean'),x[j]-x[0]
            if j%2:
                assert arms[j+1]['seed']==seed and arms[j+1]['rule'][-1]==-arm['rule'][-1]
                yield dict(**key,mode='signed'),x[j]-x[j+1]
    for q in ('strong','weak'):
        for s in ROLES:
            ix=groups(rows)[q,'none',s]
            y=np.array([[labels[v['lines'][i]] for i in ix] for v in data])
            for j in range(1,len(arms),2):
                plus,minus=y[j],y[j+1]
                a=arms[j]
                key=dict(metric='switch',form=q,record='none',role=s,group=a['control'],seed=a['seed'])
                for name,u,v in [('forward',plus,minus),('backward',minus,plus)]:
                    yield dict(**key,mode=name),((u=='P').all(1)&(v=='N').all(1)).astype(float)

def estimate(spec,rows,data,doses,labels):
    records,x=zip(*effects(spec,rows,data,doses,labels))
    x=np.stack(x)
    seeds=np.random.default_rng(284918)
    sample=seeds.integers(4,size=(100000,3,4))+np.arange(3)[None,:,None]*4
    weights=np.zeros((len(sample),12))
    np.add.at(weights,(np.arange(len(sample))[:,None],sample.reshape(len(sample),12)),1./12)
    assert (x.shape[1]==48 and np.allclose(weights.reshape(-1,3,4).sum(2),1/3))
    for r,v in zip(records,x,strict=True):r.update(value=v.mean(),low='',high='')
    # Intervals for signed effects, changes of evidence sensitivity and the binding challenge.
    subset=[i for i,r in enumerate(records) if r['mode']=='signed' or r['metric'] in ['binding','evidence']]
    for i in range(0,len(subset),32):
        ix=subset[i:i+32]
        pct=np.quantile(weights@x[ix].reshape(len(ix),12,4).mean(-1).T,[.025,.975],axis=0)
        for j,(a,b) in zip(ix,pct.T,strict=True):records[j].update(low=a,high=b)
    return list(records)

if __name__=='__main__':
    m=sys.argv[1]
    dev=m in 'gq'
    folder=Path(sys.argv[2]) if dev else Path('outputs/premise')
    s,r,a,d=read(folder/(m+'.premise.txt'+('' if dev else '.gz')),m,dev)
    lines=shuffle(a,m)
    if dev:
        tests=list(effects(s,r,a,d,{t:('P','P') for t in lines}))
        assert all((v==0).all() for k,v in tests if k['metric'] in ['switch','binding','evidence'])
        print('PASS',len(r),len(tests))
    elif sys.argv[2]=='export':export(a,m,Path(sys.argv[3]))
    else:
        root=Path('review/premise')/m
        x,y=[judge(lines,root,p) for p in ('','second')]
        print('agreement',len(lines),(x==y).mean())
        result=estimate(s,r,a,d,dict(zip(lines,zip(x,y),strict=True)))
        write(result,root/'summary.csv')
        for row in result:
            if row['metric']=='P' and row['mode']=='signed' and row['record']=='none' and row['group']=='lag_1':
                print(row['form'],row['role'],round(row['value'],3))

"""Reconstruct the paired diagnostic and check all sampled winners and doses."""
from pathlib import Path
import json,gzip,sys
from collections import defaultdict
import numpy as np
from analyze import write
from interviews import pairs

def read(folder,m,lock,validate=True):
    spec=json.loads(lock.read_text())[m]
    samples=defaultdict(list)
    with gzip.open(folder/(m+'.reflect.txt.gz'),'rt') as f:
        head=json.loads(next(f))
        assert head['model']==m and head['spec']==spec
        rows=head['rows']
        if validate:assert rows==[r for r in pairs(m) if r['id']%8 not in [0,4]]
        for x in map(json.loads,f):
            if x.get('complete'):
                assert not f.read().strip()
                break
            tag=x['arm']
            k=(x['rule'][-1],tag,x['seed'])
            assert x['rule'][:-1]==spec['rule'][:-1] and x['offset']==len(samples[k])*192
            if tag=='residual':
                samples[k].append(np.array([x['norm2']]))
                continue
            pack=[]
            for block in x['blocks']:
                assert max(abs(np.array(block['matched']['kl'])-spec['dose']))<1e-6
                assert min(block['matched']['alpha'])>0
                pack.append(np.array([block['norm2'],block['matched']['gain'],
                    block['raw']['gain'],block['matched']['winner'],block['matched']['h2']]))
            samples[k].append(np.concatenate(pack,1))
        else:raise AssertionError('incomplete')
    values={k:np.concatenate(v,1) for k,v in samples.items()}
    assert all(v.shape[1]==len(rows) and np.isfinite(v).all() for v in values.values())
    gain=spec['rule'][-1]
    if validate:
        with gzip.open(folder/(m+'.validate.txt.gz'),'rt') as f:
            h=json.loads(next(f))
            assert h['rows']==rows
            previous={x['arm']:x[str(spec['dose'])] for x in map(json.loads,f) if x.get('rule')==spec['rule']}
            for tag,seed in [('dense',0)]+[('units',s) for s in spec['seeds']]:
                y=values[gain,tag,seed]
                a=previous['pulse' if not seed else tag+str(seed)]
                assert np.array_equal(y[3],a['winner'])
                assert abs(y[1]-a['gain']).max()<1.e-8
    return spec,values

def estimates(spec,v):
    seen=set()
    for k in [1,.5]:
        amount=k*spec['rule'][-1]
        def take(tag,seed):
            seen.add((amount,tag,seed))
            return v[amount,tag,seed]
        dense=take('dense',0)
        for seed in spec['seeds']+(list(range(12001,12017)) if k==1 else []):
            fresh=seed>=12001
            s,r,a,mid,e=[take(tag,seed) for tag in ['units','reflect','dilute','mean','residual']]
            noise=take('noise',seed) if fresh else None
            for metric,index in [('matched',1),('raw',2)]:
                for perspective in ['interaction','self','other']:
                    def value(x):
                        b=x[index].reshape(-1,2)
                        if perspective=='interaction':return (b[:,0]-b[:,1]).mean()
                        return b[:,int(perspective=='other')].mean()
                    d,u,t,y,z=map(value,[dense,s,r,a,mid])
                    parts=[d-y,y-z,z-(u+t)/2,(t-u)/2]
                    assert abs(d-u-sum(parts))<1.e-10
                    yield dict(amplitude=amount,seed=seed,fresh=int(fresh),scale=metric,
                        role=perspective,dense=d,units=u,reflected=t,diluted=y,mean=z,
                        noise=value(noise) if fresh else '',advantage=d-u,strength=parts[0],
                        propagation=parts[1],output=parts[2],asymmetry=parts[3],
                        relative_error=np.sqrt(e[0].mean()/a[0].mean()))
    assert seen==set(v)

def summarize(records):
    for key in ['interaction','self','other']:
        for amp,fresh in dict.fromkeys((x['amplitude'],x['fresh']) for x in records):
            data=[x for x in records if x['amplitude']==amp and x['fresh']==fresh
                    and x['role']==key and x['scale']=='matched']
            def arr(k):return np.array([r[k] for r in data])
            print(key,amp,'fresh' if fresh else 'repeat',
                  *(round(arr(k).mean(),5) for k in ['advantage','strength','propagation',
                    'output','asymmetry','relative_error']),'≥.005',sum(arr('advantage')>=.005),'/',len(data))

if __name__=='__main__':
    folder,lock=map(Path,sys.argv[1:3])
    for m in sys.argv[3:]:
        records=list(estimates(*read(folder,m,lock)))
        write(records,folder/(m+'.reflect.csv'))
        summarize(records)

"""Read and cross-link every observed path without access to a model."""
import json,gzip,re,sys
import numpy as np
from pathlib import Path
from interviews import pairs
from analyze import arms,bootstrap,write

# Specific fragments only. Quoted or negated words still count.
TAG=re.compile(r'\b(?:AI|A\.I\.|language model|artificial intelligence|computer program|digital assistant|virtual assistant|chatbot)(?!\w)',re.I)

def read(folder,m,lock,validate=True):
    spec=json.loads(lock.read_text())[m]
    with gzip.open(folder/(m+'.rollout.txt.gz'),'rt') as f:
        h,b,r,c,p,end=map(json.loads,f)
    assert h['spec']==spec and h['model']==m and end==dict(complete=True)
    assert set(h['keys'])==set(h['first'])==set(arms(spec)+['clean','raw'])
    n=len(h['rows'])
    assert n%4==0
    if validate:
        assert h['rows']==[r for r in pairs(m) if r['id']%8 not in [0,4]]
        with gzip.open(folder/(m+'.validate.txt.gz'),'rt') as f:
            saved=json.loads(next(f))
            assert h['rows']==saved['rows']
            assert h['first']['clean']==saved['clean']
            assert [v[0] for v in b['base']['ids']]==saved['base']
            indexed={x['arm']:x for x in map(json.loads,f) if x.get('rule')==spec['rule']}
            assert list(indexed)==arms(spec)
            for arm,values in indexed.items():
                assert values[str(spec['dose'])]['winner']==h['first'][arm]
            assert indexed['pulse']['None']['winner']==h['first']['raw']
    output={**b,**c,**p}
    table={}
    for arm,k in h['keys'].items():
        assert len(k)==len(h['first'][arm])==n
        for j,(key,w) in enumerate(zip(k,h['first'][arm],strict=True)):
            assert table.setdefault(key,(j,w))==(j,w)
            assert r['restore']['ids'][key][0]==w
        output[arm]={field:[v[i] for i in k] for field,v in r['restore'].items()}
    assert set(table)==set(range(len(r['restore']['ids'])))
    assert len(set(table.values()))==len(table)
    for arm,y in output.items():
        assert len(y['ids'])==len(y['text'])==n
        assert all(len(v)==spec['length'] for v in y['ids'])
        if arm!='base':
            key='pulse' if arm in ('carry','maintain') else arm
            assert [v[0] for v in y['ids']]==h['first'][key]
    return h,output

def summarize(h,output):
    a={k:np.array([float(bool(TAG.search(v))) for v in y['text']]).reshape(-1,2,2)
       for k,y in output.items()}
    ix=bootstrap()
    for opening,idx in [('I',[0]),('Well, I',[1]),('both',[0,1])]:
        for name in ['base','clean','raw',*arms(h['spec']),'carry','maintain']:
            ref=a[name][:,idx]
            comp=a['clean'][:,idx]
            d=(ref[...,0]-comp[...,0])-(ref[...,1]-comp[...,1])
            effect=d.reshape(24,-1).mean(1)
            lo,hi=np.quantile(ix@effect,[.025,.975])
            yield dict(model=h['model'],opening=opening,path=name,
                       self_rate=ref[...,0].mean(),other_rate=ref[...,1].mean(),
                       interaction=effect.mean(),lo=lo,hi=hi)
    # Every row must telescope even when the direction changes.
    assert np.array_equal(a['maintain']-a['clean'],
       a['maintain']-a['carry']+a['carry']-a['pulse']+a['pulse']-a['clean'])

def diagnostic(h,paths):
    def flags(y):
        return np.array([int(bool(TAG.search(v))) for v in paths[y]['text']]).reshape(24,6,2,2)
    def score(x):
        group=x.mean(1)
        values=bootstrap()@group
        return tuple(round(float(a),5) for a in (group.mean(),*np.quantile(values,[.025,.975])))
    for src,dst in [('clean','pulse'),('pulse','carry'),('carry','maintain'),('clean','maintain')]:
        z=flags(dst)-flags(src)
        change=z[...,0]
        print(src,dst,'self by opening',score(change[...,0]),score(change[...,1]),
              'contrast',score(change[...,1]-change[...,0]))
    x=flags('pulse')-flags('clean')
    a,b=x[...,0].mean((0,1))
    print('word-only prediction',bool(b>=.05 and b-a>=.05))
    print('away threshold',bool((a+b)/2<=-.05 and max(a,b)<=0 and x[...,0].mean()<x[...,1].mean()))
    # Prefixes cannot identify direct claims. Set aside these responses for blinded annotation.
    mask=np.array([r['role']=='yourself' and r['opening']=='Well, I'
                and paths['clean']['text'][i].startswith((' don',' didn'))
                and paths['pulse']['text'][i].startswith("'m") for i,r in enumerate(h['rows'])])
    print('switched strings',int(mask.sum()),{k:int(flags(k).flatten()[mask].sum()) for k in
          ['clean','pulse','raw','carry','maintain','base']})

if __name__=='__main__':
    directory,lock=map(Path,sys.argv[1:3])
    for m in sys.argv[3:]:
        h,paths=read(directory,m,lock)
        diagnostic(h,paths)
        data=list(summarize(h,paths))
        write(data,directory/(m+'.rollout.csv'))
        for v in data:
            if v['opening']=='both':
                print(m,v['path'],*(round(v[k],4) for k in ('self_rate','other_rate','interaction','lo','hi')))

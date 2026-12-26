"""Position and content effects of perturbing the two identical-length prompt slots."""
import sys,json,gzip
from pathlib import Path
from collections import defaultdict
import numpy as np
from moving import plan,prepare
from model import tokenizer
from analyze import write,bootstrap
from validate_phase import validation
from interviews import questions

def read(path,m,dev=False):
    t=tokenizer(m,1)
    values=defaultdict(list)
    with (path.open() if dev else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        h=take()
        spec=h['spec']
        assert h['model']==m
        if not dev:assert spec==plan(m)
        for first in (True,False):
            rows,batch,sites=prepare(t,m,spec,first,'cpu')
            assert take()==dict(first=first,rows=rows)
            if first:
                keep=sites
                stored=batch['input_ids']
            else:
                assert np.array_equal(keep,sites)
                ix=rows[0]['start']
                assert np.array_equal(stored[:,ix:ix+5],batch['input_ids'][:,ix+5:ix+10])
                assert np.array_equal(stored[:,ix+5:ix+10],batch['input_ids'][:,ix:ix+5])
                assert np.array_equal(stored[:,ix+10:],batch['input_ids'][:,ix+10:])
            for j in range(0,len(rows),32):
                block=rows[j:j+32]
                b,c=[np.array([x[k] for x in block]) for k in ['base','clean']]
                for cell in [None]+spec['cells']:
                    d=take()
                    assert d['cell']==cell and d['offset']==j
                    x=d['metrics']
                    g=np.asarray(x['gap'])
                    w=np.asarray(x['winner'])
                    data=np.array([g,x['rest'],g>0,w==b,w==c,x['kl']],float)
                    assert data.shape==(6,len(block)) and np.isfinite(data).all() and data[5].min()>-1.e-8
                    if cell is None:assert abs(data[5]).max()<1.e-7
                    values[first,tuple(cell or ())].append(data.reshape(6,-1,2))
        assert take()==dict(complete=True) and not f.read()
    items=[validation(m)[r['index']] for r in rows[::2]]
    result={k:np.concatenate(a,axis=1) for k,a in values.items()}
    assert all(v.shape==(6,len(items),2) for v in result.values())
    return items,result

def crossed(a,b,x,y):
    # a,b = first or second slot under cue-first. x,y = first or second under cue-second.
    return dict(speaker=(a+y)/2,foil=(b+x)/2,content=(a-b+y-x)/2,
                position=(a-b+x-y)/2,cue_first=a-b,cue_second=y-x)

def effects(change):
    slots={}
    for bits,label in [(0,'alone'),(4,'with_body')]:
        a,b,x,y=[change[i,j+bits] for i in [True,False] for j in [1,2]]
        slots.update({label+'_'+k:v for k,v in crossed(a,b,x,y).items()})
    for name,k in [('body',4),('both_body',7)]:
        slots[name]=(change[True,k]+change[False,k])/2
    slots['body_minus_speaker']=slots['body']-slots['alone_speaker']
    slots['interaction']=slots['with_body_content']-slots['alone_content']
    return slots

def tables(items,values):
    labels=['gap','rest','flip','hit','retain','kl']
    details=[]
    for (first,cell),v in values.items():
        k,a,arm,s=cell if cell else (0,0,'clean',0)
        for role,idx in [('self',0),('name',1)]:
            details.append(dict(first=first,slot=k,amount=a,arm=arm,seed=s,role=role,
                **dict(zip(labels,v[:,:,idx].mean(1),strict=True))))
    topics=list(dict.fromkeys(x['block'] for x in questions()))
    mat=np.array([[float(r['block']==z) for z in topics] for r in items])
    assert (mat.sum(1)==1).all()
    draws=bootstrap()
    den=draws@mat.sum(0)
    weights=draws[den>0]/den[den>0,None]
    def change(a,arm,seed):
        return {(first,k):values[first,(k,a,arm,seed)]-values[first,()]
              for first in [True,False] for k in [1,2,4,5,6,7]}
    entries=[]
    saved=[]
    for a in [.38,-.38,.48,-.48]:
        for effect,z in effects(change(a,'lag_1',0)).items():
            for term,(x,y) in zip(labels,z.transpose(0,2,1),strict=True):
                for role,v in [('self',x),('name',y),('paired',x-y)]:
                    if term=='gap':saved.append((len(entries),v@mat))
                    entries.append(dict(amount=a,effect=effect,term=term,role=role,
                                       mean=v.mean(),low='',high=''))
    for i in range(0,len(saved),30):
        idx,vec=zip(*saved[i:i+30])
        ci=np.quantile(weights@np.stack(vec,axis=1),[.025,.975],axis=0)
        for j,(lo,hi) in zip(idx,ci.T,strict=True):entries[j].update(low=lo,high=hi)
    seeds=range(40201,40265)
    grouped=defaultdict(list)
    for seed in seeds:
        for effect,z in effects(change(.38,'sign_1',seed)).items():
            x,y=z[0].mean(0)
            grouped[effect].append(x-y)
    counts=np.random.default_rng(259107).multinomial(64,np.full(64,1/64),size=20000)
    dispersion=spread(grouped,counts)
    return details,entries,dispersion

def spread(grouped,counts):
    n=counts.shape[1]
    assert all(len(x)==n for x in grouped.values()) and np.all(counts.sum(1)==n)
    samples={}
    for k,vec in grouped.items():
        v=np.array(vec)
        w=np.vstack([np.ones(n),counts])
        mean=w@v/n
        samples[k]=np.sqrt(np.maximum(0,(w@(v**2)-n*mean**2)/(n-1)))
    for k,a,b in [('speaker_over_foil','alone_speaker','alone_foil'),
                   ('body_over_all','body','both_body')]:
        assert (samples[b]>0).all()
        samples[k]=samples[a]/samples[b]
    out=[]
    for k,v in samples.items():
        lo,hi=np.quantile(v[1:],[.025,.975])
        out.append(dict(effect=k,estimate=v[0],low=lo,high=hi))
    return out

def test():
    assert crossed(2,0,0,2)['content']==2 and crossed(2,0,0,2)['position']==0
    assert crossed(2,0,2,0)['position']==2 and crossed(2,0,2,0)['content']==0
    x=np.random.default_rng(13).normal(size=64)
    w=np.random.default_rng(27).multinomial(64,np.full(64,1/64),size=200)
    d=spread(dict(alone_speaker=x*2,alone_foil=x,body=x,both_body=x*3),w)
    assert np.isclose(d[-2]['estimate'],2) and np.isclose(d[-1]['high'],1/3)
    assert np.isclose(d[1]['low'],np.quantile([np.std(np.repeat(x,u),ddof=1) for u in w],.025))

if __name__=='__main__':
    test()
    m=sys.argv[1]
    dev=m in 'gq'
    p=Path(sys.argv[2]) if dev else Path('outputs/moving')
    items,values=read(p/(m+'.moving.txt'+('' if dev else '.gz')),m,dev)
    if dev:print('PASS',m,len(items),len(values))
    else:
        for k,data in zip(['detail','effects','spread'],tables(items,values),strict=True):
            write(data,p/(m+'.'+k+'.csv'))
            for r in data:
                if k=='spread' and '_over_' in r['effect']:print(m,r)
                if k=='effects' and r['term']=='gap' and r['role']=='paired' and r['amount']>0 and r['effect'] in ('alone_content','body_minus_speaker'):print(m,r)

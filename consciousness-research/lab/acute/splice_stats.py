"""Replay factorial contrasts at every cut, scoring both roles on the same tokens."""
import json,gzip,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from splice import plan,prepare
from model import tokenizer
from validate_phase import validation
from analyze import bootstrap,write
from interviews import questions

def read(path,m,dev=False):
    with (path.open() if dev else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        h=take()
        spec=h['spec']
        if not dev:assert spec==plan(m)
        rows,_=prepare(m,tokenizer(m,1),spec,'cpu')
        assert rows==h['rows'] and m==h['model']
        values=defaultdict(list)
        maximum=defaultdict(float)
        def audit(tag,x):
            assert len(x)==len(part) and np.isfinite(x).all()
            maximum[tag]=max(maximum[tag],max(x))
        for i in range(0,len(rows),32):
            part=rows[i:i+32]
            assert take()==dict(offset=i)
            base=take()
            b,c=[np.array([r[key] for r in part]) for key in ('base','clean')]
            k=np.array(base['competitor'])
            assert (k!=c).all() and (k!=b).all() and np.array_equal(k[::2],k[1::2])
            assert all(len(set(a[j:j+2]))==1 for a in [b,c] for j in range(0,len(part),2))
            def add(key,d):
                w=np.array(d['winner'])
                g=np.array(d['gap'])
                a=np.array([g,d['decoy'],d['log_rest'],(g>0),w==b,w==c,d['kl']],float)
                assert a.shape==(7,len(part)) and np.isfinite(a).all()
                values[key].append(a.reshape(7,-1,2))
            add('clean',base['clean'])
            if i==0:cuts=base['cuts']
            assert cuts==base['cuts'] and len(set(cuts))==3
            for cut in cuts:
                r=take()
                assert r['cut']==cut
                for tag in ['swapped','erased']:audit(tag,r[tag])
                add(('pool',cut),r['pool'])
            for j,arm in enumerate(spec['arms']):
                data=take()
                assert data['arm']==arm
                add(j,data['raw'])
                for cut in cuts:
                    r=take()
                    assert r['cut']==cut
                    audit('donor',r['donor'])
                    assert len(r['paths'])==(20 if j==0 and cut==cuts[0] else 2)
                    for key,d in r['paths'].items():add((j,cut,key),d)
        assert take()==dict(complete=True) and not f.read()
    print(m,'errors',dict(maximum),'pass',max(maximum.values())<=.001)
    x={k:np.concatenate(v,1) for k,v in values.items()}
    assert all(v.shape==(7,len(rows)//2,2) for v in x.values())
    items=[validation(m)[r['index']] for r in rows[::2]]
    return spec,cuts,items,x

def decompose(y00,y10,y01,y11):
    common=((y10-y00)+(y11-y01))*.5
    role=((y01-y00)+(y11-y10))*.5
    assert np.allclose(common+role,y11-y00,atol=1e-10,rtol=0.)
    return dict(total=y11-y00,shared=common,role=role,role_give=y01-y00,role_restore=y11-y10,
            dominance=role-common,interaction=y11-y01-y10+y00)

def effects(spec,cuts,x):
    for j,arm in enumerate(spec['arms']):
        for cut in cuts:
            y=x['clean'],x[j,cut,'shared'],x[j,cut,'role'],x[j]
            d=decompose(*y)
            d.update(clean=x['clean'],treated=x[j],pooled=x['pool',cut])
            if j==0 and cut==cuts[0]:
                for site in ['cue','rest','tail']:
                    for kind in ['both','shared','role']:
                        name=site+'_'+kind
                        d[name+'_give']=x[j,cut,name+'_give']-x['clean']
                        d[name+'_restore']=x[j]-x[j,cut,name+'_restore']
                d['cue_below_half']=d['total']/2-d['cue_both_restore']
            for name,v in d.items():
                for term,arr in zip(['gap','third','rest','flip','hit','retain','kl'],v,strict=True):
                    a,b=arr.T
                    for role,change in [('self',a),('name',b),('paired',a-b)]:
                        yield dict(group=arm['control'],seed=arm['seed'],cut=cut,term=term,role=role,
                                   effect=name,mean=change.mean()),change

def summarize(spec,cuts,items,x,dev=False):
    table,values=zip(*effects(spec,cuts,x))
    topics=list(dict.fromkeys(x['block'] for x in questions()))
    mat=np.array([[float(r['block']==z) for z in topics] for r in items])
    assert (mat.sum(1)==1).all()
    ix=bootstrap() if not dev else np.ones((2,len(topics)))
    den=ix@mat.sum(0)
    weights=ix[den>0]/den[den>0,None]
    # Intervals for the predeclared log-odds statistics, all controls and all cuts.
    subset=[i for i,r in enumerate(table) if r['term']=='gap' and r['effect'] not in ['clean','treated','pooled']]
    for r in table:r.update(low='',high='')
    for k in range(0,len(subset),32):
        part=subset[k:k+32]
        draws=weights@(mat.T@np.stack([values[i] for i in part],axis=1))
        for j,(lo,hi) in zip(part,np.quantile(draws,[.025,.975],axis=0).T,strict=True):
            table[j].update(low=lo,high=hi)
    return table

if __name__=='__main__':
    m=sys.argv[1]
    dev=m in 'gq'
    root=Path(sys.argv[2]) if dev else Path('outputs/splice')
    spec,cuts,items,x=read(root/(m+'.splice.txt'+('' if dev else '.gz')),m,dev)
    rows=summarize(spec,cuts,items,x,dev)
    write(rows,root/(m+'.effects.csv'))
    print(m,'n',len(items),'replayed chat winners',int(x['clean'][5,:,0].sum()))
    for r in rows:
        if r['group']=='lag_1' and r['term']=='gap' and r['role']=='paired' and r['effect'] in (
                'total','shared','role','dominance','cue_below_half'):
            print(r['cut'],r['effect'],*(round(r[k],3) for k in ['mean','low','high']))

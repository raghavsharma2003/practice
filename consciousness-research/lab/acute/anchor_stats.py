"""Identify the owner-order effect on the exact same input before attributing a role error."""
from collections import defaultdict
from pathlib import Path
import gzip,json,sys
import numpy as np
from anchor import grid,setup,REFERENCES
from topic_counts import counts
from analyze import bootstrap,write
from binding_stats import grid_scores,digest,enrich,ratings,shuffle,masked

def metrics(diff,position):
    # Last axes are mapping, order, context role. A value of zero denotes another winner.
    assert diff.shape[-2:]==(2,2) and (position[...,0,:]==-position[...,1,:]).all()
    first=diff*position
    sw=((first==1).all(-2).astype(int)-(first==-1).all(-2)).mean((1,2))
    partial=(first.sum(-2)*(first==0).any(-2)).mean((1,2))*.5
    order=first.mean((1,2,3))
    np.testing.assert_allclose(order,sw+partial)
    hit=diff==1
    miss=diff==-1
    result=dict(order=order,follow_first=(first==1).all(-2).mean((1,2)),
            follow_second=(first==-1).all(-2).mean((1,2)),partial=partial,
            original=hit.mean((1,2,3)),opposite=miss.mean((1,2,3)),
            either=(diff!=0).mean((1,2,3)),direction=diff.mean((1,2,3)),
            self_role=hit[...,0].mean((1,2)),name_role=hit[...,1].mean((1,2)),
            all_original=hit.all((1,2,3)),all_opposite=miss.all((1,2,3)))
    for j,label in enumerate(['self','named']):
        personal=diff*np.array([1,-1])*(1 if not j else -1)
        result[label+'_map']=(personal==1).mean((1,2,3))
    return result

def read(m,p,old):
    t,spec,rows=setup(m)
    tiny=m in 'gq'
    buckets=defaultdict(lambda:defaultdict(list))
    with (p.open() if tiny else gzip.open(p,'rt')) as u,(old.open() if tiny else gzip.open(old,'rt')) as v:
        assert json.loads(next(u))==json.loads(next(v))==dict(model=m,spec=spec,rows=rows)
        for i in range(0,len(rows),48):
            part=rows[i:i+48]
            groups=grid(t,part,tiny)
            for arm in (spec['arms'][:1] if tiny else spec['arms']):
                h,d=json.loads(next(u)),json.loads(next(v))
                assert h['offset']==d['offset']==i and h['arm']==d['arm']==arm
                assert all(h[s]==d[s] for s in ['intact','layers','where'])
                if tiny:print('Diagnostic split TV difference',np.max(abs(np.array(h['tv'])-np.array(d['tv']))))
                else:assert h['tv']==d['tv']
                audit=h['audit']
                assert audit['calls']==[4+len(groups)*2,0] and audit['errors']==0
                assert audit['tensors']==d['audit']['tensors']
                k=arm['control'] if arm else 'clean'
                for mode in ['same','exchange']:
                    assert h[mode]['story']==d[mode]['story']
                    output=h[mode]['puzzle']
                    grid_scores(groups,output)
                    for label in REFERENCES:
                        delta=[]
                        pos=[]
                        for g,z in zip(groups,output,strict=True):
                            if g['test'][0]!=label:continue
                            _,a,b,flip=g['test']
                            if label=='position' and not flip:
                                ref=next(x for x in d[mode]['puzzle'] if x['test']==['compose',a,b])
                                assert ref==dict(z,test=ref['test'])
                            win=np.array(z['top'])
                            target=np.array(g['targets'])
                            delta.append((win==target[:,0]).astype(int)-(win==target[:,1]))
                            pos.append(np.where(np.array(g['first'])==np.arange(len(win))%2,1,-1))
                        def shape(z):return np.stack(z,1).reshape(len(part)//2,2,-1,2).transpose(0,2,3,1)
                        x=metrics(shape(delta),shape(pos))
                        for term,value in x.items():buckets[k,mode,label][term].extend(value)
        assert json.loads(next(u))==dict(complete=True) and not u.read()
        if not tiny:assert json.loads(next(v))==dict(complete=True) and not v.read()
    return {k:{j:np.asarray(x) for j,x in v.items()} for k,v in buckets.items()}

def records(m,out,old):
    text,s=digest(old,m)
    lines=shuffle(masked(text),m)
    folder=Path('review/binding')/m
    a,b=[ratings(lines,folder,p) for p in ('','second')]
    enrich(text,s,dict(zip(lines,zip(a,b),strict=True)))
    for (arm,mode,label),v in out.items():
        values=dict(v)
        if label=='retrieval':
            base=out[arm,mode,'position']
            values.update(order_reduction=base['order']-v['order'],gain=v['original']-base['original'])
            if mode=='same':
                for term in ('self_role','name_role'):
                    values[term+'_change']=v[term]-out['clean',mode,label][term]
            else:
                folder=s[arm,mode]
                values.update(story=folder['story_direction'],copy=folder['read_direction'],
                        gap=folder['story_direction']-v['direction'],
                        strict=folder['strict_copy']*v['all_opposite']*out[arm,'same',label]['all_original'])
        for term,x in values.items():yield dict(arm=arm,mode=mode,task=label,term=term),x

def intervals(cells):
    w=counts(bootstrap())
    for j in range(0,len(cells),32):
        part=cells[j:j+32]
        means=np.stack([x.reshape(24,8).mean(1) for rec,x in part],1)
        lo,hi,l6,l4,l8,h8=np.quantile(w@means/24,[.025,.975,.025/6,.025/4,.025/8,1-.025/8],axis=0)
        for k,(row,x) in enumerate(part):
            yield dict(**row,mean=x.mean(),lo=lo[k],hi=hi[k],lower6=l6[k],lower4=l4[k],
                lower8=l8[k],upper8=h8[k])

def criteria(table):
    by={(v['arm'],v['mode'],v['task'],v['term']):v for v in table}
    def show(v,cut,bound,minimum=0,sign=1,strict=False):
        value=sign*v['mean']
        low=v[bound]*sign
        return dict(metric=v['term'],estimate=value,required=cut,bound=low,
                    bound_must_exceed=minimum,
                    passed=(value>cut if strict else value>=cut) and low>minimum)
    for label,term,cut in [('position','order',.3),('retrieval','order_reduction',.2),('retrieval','gain',.1)]:
        yield show(by['clean','same',label,term],cut,'lower6')
    for term in ['self_role','name_role']:
        baseline=by['clean','same','retrieval',term]['mean']
        r=show(by['lag_1','same','retrieval',term+'_change'],-.05,'lower4',-.05)
        r['passed']=r['passed'] and baseline>=.8
        yield r
    for term,cut,sign in [('direction',.20,-1),('copy',.80,-1),('story',.10,1),('gap',.30,1)]:
        yield show(by['lag_1','exchange','retrieval',term],cut,
                   'lower8' if sign>0 else 'upper8',sign=sign,strict=term=='gap')

def test():
    from itertools import product
    d=np.array(list(product(range(-1,2),repeat=4))).reshape(-1,1,2,2)
    pos=np.ones_like(d)*np.array([[1,-1],[-1,1]])
    assert len(metrics(d,pos)['order'])==81
    assert (metrics(pos,pos)['order']==1).all()
    assert (metrics(-pos,pos)['follow_second']==1).all()
    assert (metrics(np.ones_like(d),pos)['order']==0).all()
    print('PASS 81 complete and partial table-switch patterns')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':test()
        elif m in 'gq':
            p=Path('/tmp/anchortrial')/(m+'.anchor.txt')
            print('CPU',len(read(m,p,Path('/tmp/anchor_base')/(m+'.binding.txt'))))
        else:
            root=Path('outputs/anchor')
            old=Path('outputs/binding')/(m+'.binding.txt.gz')
            a=read(m,root/(m+'.anchor.txt.gz'),old)
            data=list(intervals(list(records(m,a,old))))
            write(data,root/(m+'.anchor.csv'))
            write(list(criteria(data)),root/(m+'.criteria.csv'))
            for v in data:
                if v['mode']=='same' and v['arm']=='clean' and v['task'] in ('position','retrieval') and v['term'] in ('order','order_reduction','gain','original'):
                    print(m,v['task'],v['term'],v['mean'],v['lower6'])
                if v['mode']=='exchange' and v['arm']=='lag_1' and v['task']=='retrieval' and v['term'] in ('direction','gap','strict'):
                    print(m,v['term'],v['mean'],v['lower8'],v['upper8'])

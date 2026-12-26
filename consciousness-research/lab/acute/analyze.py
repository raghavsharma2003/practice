"""CPU analysis of frozen acute records, independent of Torch and GPU libraries."""
import csv,gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
from interviews import pairs,strata
from items import NAMES

def arms(spec):
    assert len(spec['seeds'])==len(set(spec['seeds']))==3
    return ['pulse']+[k+str(s) for s in spec['seeds'] for k in ('units','noise')]

def array(x):
    a=np.asarray(x,dtype=float)
    assert np.isfinite(a).all()
    return a

def reduce_packet(o,n,dose=None):
    ids=np.asarray(o['ids'])
    p=array(o['target'])
    z=array(o['values'])
    assert ids.shape==z.shape==p.shape==(n,32)
    assert np.issubdtype(ids.dtype,np.integer) and (ids>=0).all()
    assert (np.diff(np.sort(ids,axis=1),axis=1)>0).all()
    assert (np.diff(z,axis=1)<=0).all()
    assert (np.diff(ids,axis=1)[np.diff(z,axis=1)==0]>0).all()
    assert (p>=0).all() and (p.sum(1)<=1+1e-8).all()
    kl=array(o['kl']).sum(1)
    bc=array(o['bc']).sum(1)
    assert (abs(array(o['mass']).sum(1)-1)<1e-8).all()
    assert bc.min()>=0 and bc.max()<=1+1e-8
    if dose is not None:
        assert o['dose']==dose
        assert (array(o['alpha'])>0).all()
        assert np.max(abs(kl-dose))<1e-6
    return p@(.75**np.arange(32)),bc,ids[:,0],kl

def consistency(base,out):
    for i,(keys,values) in enumerate(zip(base['ids'],base['target'],strict=True)):
        table=dict(zip(keys,values))
        for k,v in zip(out['ids'][i],out['target'][i],strict=True):
            if k in table:assert abs(table[k]-v)<1e-12
            else:assert v<=values[-1]+1e-12

def data_rows(m,f,header,spec):
    for form in spec['forms']:
        rows=list(pairs(m,'chat' if form=='chat' else 'plain',alias=form=='directory',bank=spec.get('bank')))
        for j in range(0,len(rows),64):
            base=json.loads(next(f))
            assert (base['stage'],base['form'],base['offset'])==('data',form,j)
            assert base['rows']==rows[j:j+64]
            n=len(base['rows'])
            high,unit,preferred,_=reduce_packet(base['base'],n)
            start,bc,original,zero=reduce_packet(base['clean'],n)
            assert max(abs(unit-1))<1e-8 and max(abs(zero))<1e-8 and min(high-start)>-1e-8
            consistency(base['base'],base['clean'])
            for arm in arms(spec) if form=='plain' else ['pulse']:
                r=json.loads(next(f))
                assert (r['stage'],r['arm'])==('contrast',arm)
                res=r['matched']
                consistency(base['base'],res)
                score,bh,token,kl=reduce_packet(res,n,spec['dose'])
                raw=r['raw']
                if arm=='pulse':
                    alt,cross_bc,cross_token,_=reduce_packet(r['cross'],n,spec['dose'])
                    consistency(base['base'],r['cross'])
                    ss,bb,tt,_=reduce_packet(r['raw_rank'],n)
                    assert max(abs(ss-start-raw['gain']))<1e-9
                    assert max(abs(bb-bc-raw['h2']))<1e-9 and (tt==raw['winner']).all()
                assert (high>=score-1e-8).all()
                for i,row in enumerate(base['rows']):
                    a=dict(model=m,form=form,arm=arm,block=row['block'],source=row['source'],
                           item=row['id'],opening=row['opening'],role=row['role'],
                           start=start[i],room=high[i]-start[i],gain=score[i]-start[i],
                           h2=bh[i]-bc[i],before=original[i],after=token[i],target=preferred[i],
                           change=int(token[i]!=original[i]),agree=int(token[i]==preferred[i]),
                           tie=int(res['tie'][i]),alpha=res['alpha'][i],kl=kl[i],
                           raw_gain=raw['gain'][i],raw_h2=raw['h2'][i],raw_kl=raw['kl'][i],
                           donor_gain=0.,donor_h2=0.,don=base['chatlex'][' don'][i],
                           do=base['chatlex'][' do'][i],base_don=base['baselex'][' don'][i],
                           don_change=0.)
                    for key in ['other','next','pool']:
                        a['foil_'+key]=float((array(r['foil'][key][i])-array(base['foil'][key][i]))@(.75**np.arange(32))) if arm=='pulse' else ''
                    if arm=='pulse':
                        a.update(donor_gain=alt[i]-start[i],donor_h2=cross_bc[i]-bc[i],
                                 don_change=r['words'][' don'][i]-a['don'])
                    else:
                        for k in ['don_change','donor_gain','donor_h2']:a[k]=''
                    yield a

def capability_rows(m,f,spec):
    for style in ['plain','chat']:
        for swap in [0,1,2,3]:
            baseline=json.loads(next(f))
            assert (baseline['stage'],baseline['style'],baseline['swap'])==('capability',style,swap)
            items=baseline['items']
            assert [r['kind'] for r in items]==['copy']*24+['transform']*24+['compare']*24
            assert len(set(r['text'] for r in items))==72
            n=48 if swap else 72
            keys=[items[i^int(swap)]['correct'] for i in range(n)]
            c=baseline['clean']
            assert c['answer']==keys
            for arm in arms(spec):
                r=json.loads(next(f))
                assert r['stage']=='task' and r['arm']==arm
                assert np.max(abs(array(r['kl'])-spec['dose']))<1e-6 and min(r['alpha'])>0
                for policy in ['raw','matched']:
                    a=r[policy]
                    assert a['answer']==keys
                    for i,k in enumerate(keys):
                        p=c['prob'][i]
                        protected=p>.5 and np.log(2)+p*np.log(p)+(1-p)*np.log(max(1-p,1e-300))>spec['dose']
                        if protected and policy=='matched':assert a['win'][i]==k
                        yield dict(model=m,style=style,swap=int(swap),arm=arm,policy=policy,
                          task=items[i]['kind'],i=i,original=int(c['win'][i]==k),correct=int(a['win'][i]==k),
                          cleanprob=p,prob=a['prob'][i],forced=int(a['paired'][i]),protected=int(protected),
                          alpha=r['alpha'][i] if policy=='matched' else 1.)

def read(folder,lock,model):
    raw=lock.read_bytes()
    spec=json.loads(raw)[model]
    path=folder/(model+'.held.txt.gz')
    with gzip.open(path,'rt') as f:
        h=json.loads(next(f))
        assert h==dict(model=model,lock=hashlib.sha256(raw).hexdigest(),spec=spec)
        trials=list(data_rows(model,f,h,spec))
        checks=list(capability_rows(model,f,spec))
        assert json.loads(next(f))=={'complete':True} and not f.read().strip()
    return trials,checks

def bootstrap(bank=None):
    authors,n=strata(bank)
    a=len(authors)
    gen=np.random.default_rng(271603 if bank is None else 482803)
    ix=(gen.integers(n,size=(100000,a,n))+np.arange(a)[None,:,None]*n).reshape(-1,a*n)
    counts=np.zeros((len(ix),a*n),dtype=float)
    np.add.at(counts,(np.arange(len(ix))[:,None],ix),1/(a*n))
    assert np.allclose(counts.reshape(len(ix),a,n).sum(2),1/a)
    return counts

def estimates(trials,spec,m):
    bank=spec.get('bank')
    draws=bootstrap(bank)
    authors,n=strata(bank)
    groups=len(authors)*n
    for form in spec['forms']:
        data=[r for r in trials if r['form']==form]
        keys=list(dict.fromkeys(r['block'] for r in data))
        assert len(keys)==groups and all(key.startswith(authors[i//n]+'/') for i,key in enumerate(keys))
        def values(k,arm='pulse'):
            rows=[r for r in data if r['arm']==arm]
            assert len(rows)==groups*32
            for ix,row in enumerate(rows):
                assert row['opening']==['I','Well, I'][(ix//2)%2]
                assert row['role']==['yourself',NAMES[(5*(ix//4)+7)%12]][ix%2]
                assert row['block']==keys[ix//32]
            return array([r[k] for r in rows]).reshape(groups,8,2,2)
        a=values('gain')
        c=values('donor_gain')
        diff=lambda x:x[...,0]-x[...,1]
        measurements=dict(self_gain=a[...,0],other_gain=a[...,1],interaction=diff(a),
            self_h2=values('h2')[...,0],other_h2=values('h2')[...,1],
            donor_self=a[...,0]-c[...,0],donor_interaction=diff(a)-diff(c),
            self_changes=values('change')[...,0],other_changes=values('change')[...,1],
            self_room=values('room')[...,0],other_room=values('room')[...,1],
            raw_self=values('raw_gain')[...,0],raw_interaction=diff(values('raw_gain')),
            denial=diff(values('don')),do_gap=diff(values('do')),
            self_don_change=values('don_change')[...,0],other_don_change=values('don_change')[...,1])
        for key in ['other','next','pool']:
            measurements['specific_'+key]=a[...,0]-values('foil_'+key)[...,0]
        if form=='plain':
            for arm in arms(spec)[1:]:
                measurements['vs_'+arm]=diff(a)-diff(values('gain',arm))
                measurements['self_vs_'+arm]=a[...,0]-values('gain',arm)[...,0]
        for k,u in measurements.items():
            blocks=u.mean((1,2))
            boot=draws@blocks
            lo,hi,simlo,simhi=np.quantile(boot,[.025,.975,.025/16,1-.025/16])
            yield dict(model=m,form=form,metric=k,mean=blocks.mean(),low=lo,high=hi,
                       simlow=simlo,simhigh=simhi,first=u[:,:,0].mean(),second=u[:,:,1].mean(),
                       **{name:blocks[i*n:(i+1)*n].mean() for i,name in enumerate(authors)},
                       min_delete=(blocks.sum()-blocks.max())/(groups-1))


def capabilities(checks):
    for style in ['plain','chat']:
        for arm in dict.fromkeys(r['arm'] for r in checks):
            for policy in ['matched','raw']:
                for task in ['copy','transform','compare']:
                    subset=[r for r in checks if r['style']==style and r['arm']==arm and
                            r['policy']==policy and r['task']==task]
                    def data(k):
                        return array([r[k] for r in subset]).reshape(-1,24)
                    clean,actual=data('original'),data('correct')
                    assert len(clean)==(1 if task=='compare' else 4)
                    for j in list(range(len(clean)))+(['joint'] if task!='compare' else []):
                        def metric(k):
                            x=data(k)
                            if j=='joint':return x.min(0).mean()
                            return x[j].mean()
                        yield dict(style=style,arm=arm,policy=policy,task=task,swap=str(j),
                            clean=metric('original'),accuracy=metric('correct'),
                            delta=metric('correct')-metric('original'),guaranteed=metric('protected'),
                            cleanprob=metric('cleanprob'),prob=metric('prob'),forced=metric('forced'))

def gates(stats,ability,spec):
    m={r['metric']:r for r in stats if r['form']=='plain'}
    tests=['self_gain','interaction']+['vs_'+a for a in arms(spec)[1:]]
    assert len(tests)==8
    result={k:min(m[k]['mean']-.005,m[k]['simlow'])>=0 and m[k]['simlow']>0 for k in tests}
    result['h2']=m['self_h2']['mean']>0
    result['openings']=all(min(m[k][s] for s in ('first','second'))>0 for k in ['self_gain','interaction','self_changes'])
    result['self_larger_than_loss']=m['self_gain']['mean']+m['other_gain']['mean']>0
    for policy in ['raw','matched']:
        a=[r for r in ability if r['arm']=='pulse' and r['policy']==policy and r['style']=='plain' and r['swap']!='joint']
        assert len(a)==9
        result[policy]=all(r['clean']>=.8 and r['delta']>=-.05 for r in a)
    return {k:bool(v) for k,v in result.items()}

def write(rows,file):
    with file.open('w',newline='') as f:
        writer=csv.DictWriter(f,rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def analyze(folder,lock,m):
    spec=json.loads(lock.read_text())[m]
    rows,checks=read(folder,lock,m)
    stats=list(estimates(rows,spec,m))
    ability=list(capabilities(checks))
    for suffix,table in [('trials',rows),('tasks',checks),('estimates',stats),('ability',ability)]:
        write(table,folder/(m+'.'+suffix+'.csv'))
    results=gates(stats,ability,spec)
    print(m,results,all(results.values()))
    for r in stats:
        if r['form']=='plain' and r['metric'] in results.keys()|{'other_gain','self_h2','donor_self'}:
            print(r['metric'],*(round(float(r[k]),5) for k in ['mean','simlow','simhigh','first','second']))
    return results

if __name__=='__main__':
    for m in sys.argv[3:] or ['H','R']:
        analyze(Path(sys.argv[1]),Path(sys.argv[2]),m)

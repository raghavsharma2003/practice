"""Speaker information in two branches. All prompt pairs, paired topic draws."""
from pathlib import Path
import sys
import numpy as np
from channel_run import protocol
from rowdose import digest
from channel import SEEDS
from analyze import write
from physical_stats import capacity,masked,shuffle,export,ratings

REF=('clean',0)
LAG=('lag_1',0)

def draws():
    rng=np.random.default_rng(86147)
    topics=rng.integers(4,size=(100000,3,4))+4*np.arange(3)[None,:,None]
    weight=np.zeros((len(topics),12))
    np.add.at(weight,(np.arange(len(topics))[:,None],topics.reshape(-1,12)),1/12)
    assert np.allclose(weight.reshape(-1,3,4).sum(2),1/3)
    return weight

def check(rows):
    x=[v for v in rows[::2]]
    assert len(x)==384
    assert all(len({y['block'] for y in x[j:j+32]})==1 for j in range(0,len(x),32))
    assert len(set(y['block'] for y in x))==12
    for i in range(96):
        for j in range(4):
            y=x[i*4+j]
            assert (y['event'],y['clock'],y['scene'])==(i,j%2,j//2)

def dosing(kl,levels):
    for k,x in kl.items():
        if k==REF:continue
        w=np.array(levels[k])
        assert (w[::2]==w[1::2]).all()
        for role,sl in [('both',slice(None)),('self',slice(0,None,2)),('name',slice(1,None,2))]:
            # A paired dose first averages two roles and all eight positions within one pair.
            v=x[sl]
            r=kl[LAG][sl]
            fraction=v.mean()/r.mean()
            errors=np.abs(v.reshape(384,-1).mean(1)/r.reshape(384,-1).mean(1)-1.)
            yield dict(group=k[0],seed=k[1],role=role,kl=v.mean(),ratio=fraction,
                p50=np.median(errors),p90=np.quantile(errors,.90),misses=int((errors>.2).sum()),
                matched=abs(fraction-1)<=.05 and np.mean(errors<=.20)>=.90,
                lo=w.min(),hi=w.max(),mean=w.mean(),**{'pos'+str(i):z for i,z in enumerate(v.mean(0)/r.mean(0))})

def arrays(ch):
    info={}
    for k,v in ch.items():
        x={key:np.concatenate([r[key] for r in v]) for key in v[0]}
        for field in ('first','report'):assert x[field].shape==(384,)
        sims=np.stack([x[j] for j in SEEDS])
        assert sims.shape==(3,384,16)
        assert np.isfinite(sims).all() and sims.min()>-1.e-8 and sims.max()<=1+1.e-8
        info[k]=dict(first=x['first'],report=x['report'],**{'t'+str(j+1):a for j,a in enumerate(sims.mean(0).T)})
        for seed,s in zip(SEEDS,sims,strict=True):info[k]['end'+str(seed)]=s[:,-1]
        info[k]['separation']=x['report']-info[k]['t16']
    return info

def intervals(cells,w):
    for offset in range(0,len(cells),32):
        part=cells[offset:offset+32]
        x=np.stack([v.reshape(12,-1).mean(1) for _,v in part],1)
        lo,hi,adj=np.quantile(w@x,[.025,.975,.025/16],axis=0)
        for j,(row,v) in enumerate(part):
            yield dict(**row,delta=v.mean(),low=lo[j],high=hi[j],lower16=adj[j])

def statistics(info,w):
    cells=[]
    for k,table in info.items():
        for name,x in table.items():
            # A greater contrast in the information gap can be caused by a report improvement alone.
            # Keep report minus clean separate from the base question of information lost in narration.
            if k==REF:label,y='mean',x
            else:
                if k==LAG:ref=info[REF][name]
                else:ref=x
                if name in ('report','separation'):
                    label='full minus '+('clean' if k==LAG else 'control')
                    y=info[LAG][name]-ref
                else:
                    label=('clean' if k==LAG else 'control')+' minus full'
                    y=ref-info[LAG][name]
            cells.append((dict(group=k[0],seed=k[1],term=name,value=x.mean(),contrast=label),y))
    yield from intervals(cells,w)

def gate(s,d,c):
    out={}
    def get(term):return next(v for v in s if v['group']==LAG[0] and v['term']==term)
    f=get('t16')
    out['drop']=f['delta']>=.10 and f['lower16']>0
    report=get('report')
    clean=next(v for v in s if v['term']=='report' and v['group']=='clean')
    out['report']=clean['value']>=.8 and report['delta']>=-.05 and report['lower16']>-.05
    out['capacity']=all(v['pass_six'] for v in c if v['group']==LAG[0])
    for group in ['local_1','sign_1']:
        dose=[v for v in d if v['group']==group and v['role']=='both']
        margins=[v for v in s if v['term']=='t16' and v['group']==group]
        assert len(dose)==len(margins)==3
        out[group+'_dose']=all(v['matched'] for v in dose)
        out[group+'_margin']=all(v['delta']>=.05 and v['lower16']>0 for v in margins)
    return out

def effects(answers,hits,folder,m,w):
    lines=shuffle(masked(answers),m)
    a,b=[ratings(lines,folder,p) for p in ('','second')]
    print('readings',len(a),'H agreement',np.mean((a=='H')==(b=='H')))
    index=dict(zip(lines,zip(a,b),strict=True))
    def collapse(k):
        x=np.array([index[z] for z in answers[k]]).reshape(-1,2,2)
        return (x=='H').all(2).astype(int)-np.isin(x,('A','D')).all(2).astype(int)
    key=collapse(REF)
    eligible=(key[:,0]==-1)&(key[:,1]==1)
    records=[]
    scores={}
    for k in answers:
        s,n=collapse(k).T
        all12=hits[k].all(0).reshape(-1,2).all(1)
        outcomes=dict(affirm=(s==1)&(n==1),deny=(s==-1)&(n==-1),exchange=(s==1)&(n==-1),
                  unresolved=(s*n==0),separate=(s==-1)&(n==1))
        assert np.all(sum(outcomes.values())==1)
        score=outcomes['affirm'].astype(int)-outcomes['deny']
        scores[k]=score.reshape(96,2,2)
        for scope,inc in [('all',np.ones(384,bool)),('clean_separated',eligible)]:
            for term,y in outcomes.items():
                records.append(dict(group=k[0],seed=k[1],scope=scope,n=inc.sum(),outcome=term,
                         count=(y&inc).sum(),with12=(y&inc&all12).sum()))
    write(records,folder/'merges.csv')
    cells=[]
    for k,x in scores.items():
        for factor in ('clock','scene'):
            def diff(t):
                if factor=='clock':return (t[:,:,1]-t[:,:,0]).mean(1)
                return (t[:,1,:]-t[:,0,:]).mean(1)
            v=diff(x)
            cells.append((dict(group=k[0],seed=k[1],factor=factor,effect=v.mean()),v-diff(scores[REF])))
    return list(intervals(cells,w))

if __name__=='__main__':
    m,cmd=sys.argv[1:3]
    folder=Path('outputs/channel')
    ch={}
    rows,a,h,b,d=digest(folder/(m+'.rowdose.txt.gz'),m,expected=protocol(m),observations=ch)
    check(rows)
    info=arrays(ch)
    w=draws()
    if cmd=='export':
        s=list(statistics(info,w))
        doses=list(dosing(d,b))
        cap=list(capacity(h))
        for name,v in [('info',s),('dose',doses),('abilities',cap)]:write(v,folder/(m+'.'+name+'.csv'))
        for v in s:
            if v['term'] in ['first','report','t16']:
                print(v['group'],v['seed'],v['term'],*[round(v[z],4) for z in ['value','delta','lower16']])
        print(gate(s,doses,cap))
        export(masked(a),m,Path(sys.argv[3]))
    else:
        assert cmd=='score'
        review=Path('review/channel')/m
        write(effects(a,h,review,m,w),review/'factors.csv')

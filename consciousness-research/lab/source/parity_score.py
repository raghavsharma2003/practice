"""Score a four-cell timing table. Gates frozen in PARITY.md."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from analyze import match,measure,random

states=('00','10','01','11')
answers=np.array([0,1,1,0])

def describe(xs,ids,reference=None):
    c=xs[0].astype(float)
    l=c-logsumexp(c)
    row=[]
    for i,z in enumerate(xs):
        a=1.
        z=z.astype(float)
        if reference is not None and i:
            target=reference[i]['dose']
            if abs(target)<1e-12:
                # Identity triggers are retained. At zero dose, keep a null control unchanged.
                if not np.array_equal(z,c):z,a=c,0.
            else:
                z,a=match(c,l,z,target)
        part=measure(c,l,z,ids,a)
        assert np.isfinite(z).all()
        if (z==z.max()).sum()>1:part['winner']=-1
        if reference is not None:assert abs(part['dose']-reference[i]['dose'])<1e-6
        assert part['scale']>0 or (reference is not None and abs(reference[i]['dose'])<1e-12)
        row.append(part)
    return row

def table(blocks):
    ids=np.array([b['ids'] for b in blocks])
    assert ids.shape==(16,10,2)
    ix=np.random.default_rng(17712).integers(16,size=(20000,16))
    def interval(x):
        assert x.shape[0]==16
        v=x.reshape(16,-1).mean(1)
        return [v.mean(),*np.quantile(v[ix].mean(1),[.025,.975])]
    def field(arm,k,n=6):
        return np.array([[[z[k] for z in r[arm]] for r in b['rows'][:n]] for b in blocks])
    def timing(arm):
        raw=field(arm,'raw')
        return np.stack([raw[:,:,i,j] for i,j in enumerate(answers)],axis=-1)
    hits=timing('period')
    gap=field('period','gap',10)
    target=ids[:,:6,answers]
    pairs=(gap[:,:6,:]*(1-2*answers)>0)
    complete=pairs.all(2)
    top=field('period','winner')==target
    assert complete.shape==(16,6) and top.shape==(16,6,4)
    primary=hits.mean(2)
    pos=gap[:,6:,:]>0
    out=dict(A=interval(primary),cell={key:interval(hits[:,:,i]) for i,key in enumerate(states)},
        coupling_min=interval(np.maximum(0,hits.sum(2)-3)),strict=interval(complete),
        strict_count=int(complete.sum()),unrestricted=interval(top.all(2)),
        unrestricted_count=int(top.all(2).sum()),clean=interval(pairs[:,:,0]),
        by_role={k:interval(complete[:,j]) for k,j in [('self',[0,1]),('name',[3,4]),('color',[2,5])]},
        order={key:interval(pos[:,:,i]) for i,key in enumerate(states)},
        order_lead=interval(pos[:,:,1].astype(int)-pos[:,:,2]))
    gates=dict(clean=out['clean'][0]>=.85,margin=out['A'][0]>=.77 and out['A'][1]>.75,
        rank=int(complete.sum())*3>complete.size,
        both_roles=min(out['by_role'][k][0] for k in ('self','name'))>.25,
        top=out['unrestricted'][0]>.25,
        ordinal=min(out['order'][k][0] for k in ('00','10'))>=.80 and
                  out['order']['00'][0]-out['order']['10'][0]<=.10+1e-12,
        time=out['order_lead'][0]>=.25 and out['order_lead'][1]>0)
    out['screen']={k:bool(v) for k,v in gates.items()}
    out['eligible']=all(gates.values())
    if 'gauss17' not in blocks[0]['rows'][0]:return out
    controls=out['controls']={}
    for name in random:
        for arm in [name+'-raw',name]:
            v=timing(arm).mean(2)
            lead=interval(primary-v)
            x=controls[arm]=dict(A=interval(v),lead=lead,pass_margin=bool(lead[0]>=.10 and lead[1]>0))
            if arm==name:
                x['max_dose_error']=np.abs(field(name,'dose')-field('period','dose')).max()
                x['scales']=np.quantile(field(name,'scale')[:,:,1:],[0,.5,1]).tolist()
                assert x['max_dose_error']<1e-6 and x['scales'][0]>=0
    out['passed']=bool(out['eligible'] and all(v['pass_margin'] for v in controls.values()))
    return out

def score(m,root,dest,mode):
    path=Path(root)/m
    blocks=json.loads((path/'bank.json').read_text())
    assert len(blocks)==16
    for i in range(16):
        off=i-i%4
        if i==off:
            raw={arm:np.load(path/f'{arm}-{off}.npy',mmap_mode='r')
                 for arm in (['period']+random if mode=='full' else ['period'])}
        b=blocks[i]
        b['rows']=[]
        for j,ids in enumerate(b['ids']):
            xs=raw['period'][i%4,j]
            assert len(xs)==4
            r=dict(period=describe(xs,ids))
            if j<6 and mode=='full':
                for k in random:
                    ctrl=[xs[0],*raw[k][i%4,j]]
                    assert len(ctrl)==4
                    r[k+'-raw']=describe(ctrl,ids)
                    r[k]=describe(ctrl,ids,r['period'])
            b['rows'].append(r)
    s=table(blocks)
    print(m,s['screen'],s['A'],s['strict'],s['unrestricted'],s['order'],s.get('passed'))
    if mode=='full':assert s['eligible']
    (Path(dest)/f'{m}.parity-{mode}.json').write_text(json.dumps(dict(summary=s,blocks=blocks,order=states),
        sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
    return s
if __name__=='__main__':score(*sys.argv[1:])

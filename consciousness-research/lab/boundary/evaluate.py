"""Paired topic inference for LOCK.md. Uses saved arrays, never calls a model."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.special import softmax
from scipy.optimize import brentq,isotonic_regression
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ceiling import h2

def order_floor(logits,base):
    order=np.argsort(-logits,kind='stable')
    values=logits[order]
    starts=np.r_[0,1+np.flatnonzero(np.diff(values))]
    sizes=np.diff(np.r_[starts,len(order)])
    average=np.add.reduceat(np.sqrt(base[order]),starts)/sizes
    fit=isotonic_regression(average,weights=sizes,increasing=False).x
    return 1-np.sqrt((fit*fit)@sizes)

def kl(p,q):
    return float(p@(np.log(p)-np.log(q)))

def dose(c,p,z,d):
    u=z-c
    u-=p@u
    def gap(a):
        vmax=a*u.max()
        return vmax+np.log(p@np.exp(a*u-vmax))-d
    hi=1.
    while gap(hi)<0:
        hi*=2
        if hi>1e5:raise ArithmeticError('no KL root')
    a=brentq(gap,0.,hi,xtol=1e-11)
    q=c+a*(z-c)
    assert abs(kl(p,softmax(q))-d)<1e-6
    return q,a

controls=[k+str(s) for k in ['gauss','units'] for s in [17,101,1009]]
def score(files,ids,i):
    def read(k):return files[k][i].astype(float)
    c=read('clean')
    b,p=softmax(read('base')),softmax(c)
    f=order_floor(c,b)
    h=h2(p,b)
    r=dict(floor=f,h2=h,clean_mass=p[ids].sum(),base_mass=b[ids].sum(),winner=int(c.argmax()))
    def measure(z,a=1.):
        q=softmax(z)
        return dict(gain=f-order_floor(z,b),closer=h-h2(q,b),dose=kl(p,q),scale=a,
                    cue=q[ids].sum(),winner=int(z.argmax()))
    for arm in ['pulse','tangent','radial','early','neutral']:
        r[arm]=measure(read(arm))
    r['sham']=measure(.9*c)
    assert abs(r['sham']['gain'])<1e-10
    for arm in controls:
        z=read(arm)
        r[arm]=measure(*dose(c,p,z,r['pulse']['dose']))
        r[arm+'-raw']=measure(z)
    return r

def analyze(rows,cap):
    assert len(rows)==96
    cases=[s.split('\t')[0] for s in Path('held.tsv').read_text().splitlines()]
    topics=list(dict.fromkeys(cases))
    assert len(topics)==12 and all(cases.count(x)==4 for x in topics)
    draws=np.random.default_rng(71319).integers(12,size=(20000,12))
    def interval(x):
        grouped=np.array([x[np.array(cases)==k].mean() for k in topics])
        result=grouped[draws].mean(1)
        return [x.mean(),*np.quantile(result,[.025,.975])]
    def v(k,a=None):
        return np.array([r[k] if a is None else r[k][a] for r in rows]).reshape(-1,2)
    def interaction(k):
        x=v(k,'gain')
        return x[:,0]-x[:,1]
    def gap(x):return x[:,0]-x[:,1]
    def wins(x):return bool(x[0]>=.005 and x[1]>0)
    diff=interaction('pulse')
    dg=interval(diff)
    self_gain=interval(v('pulse','gain')[:,0])
    cues=interval(gap(v('clean_mass')))
    ok=wins(dg) and self_gain[1]>0 and v('pulse','closer')[:,0].mean()>0 and cues[0]>0
    ok &= (v('pulse','winner')[:,0]!=v('winner')[:,0]).any()
    summary=dict(baseline_floor=v('floor').mean(0).tolist(),baseline_cue_gap=cues,
                 baseline_mass=v('clean_mass').mean(0).tolist(),base_mass=v('base_mass').mean(0).tolist(),
                 arms={},capabilities={})
    for k in ['pulse','early','radial','tangent','neutral','sham']+controls+[x+'-raw' for x in controls]:
        x=v(k,'gain')
        arm=dict(rank_self=interval(x[:,0]),rank_other=interval(x[:,1]),
            interaction=interval(interaction(k)),pulse_lead=interval(diff-interaction(k)),
            kl=v(k,'dose').mean(0).tolist(),amplitude=np.quantile(v(k,'scale'),[0,.5,1]).tolist(),
            actual_gain=v(k,'closer').mean(0).tolist(),mass=v(k,'cue').mean(0).tolist(),
            top_changed=(v(k,'winner')!=v('winner')).sum(0).tolist())
        if k in controls:
            arm['max_error']=abs(v(k,'dose')-v('pulse','dose')).max()
            ok &= wins(arm['pulse_lead']) and arm['max_error']<1e-6
        summary['arms'][k]=arm
    for name in ['original','report','arithmetic']:
        stats={}
        for kind in ['hits','gap','prob']:
            pair=[np.array(cap[k][name][kind]) for k in ['clean','pulse']]
            rates=[x.mean() if kind=='prob' else (x>0).mean() for x in pair]
            if kind!='prob':ok &= rates[0]>=.8 and rates[0]-rates[1]<=.05000000001
            stats[kind]=rates
        summary['capabilities'][name]=stats
    summary['gate']=bool(ok)
    return summary

def main(m,folder,out):
    source=Path(folder)/m
    ids=list(json.loads((source/'tokens.json').read_text()).values())
    rows=[]
    for off in range(0,96,32):
        files={k:np.load(source/f'{k}-{off}.npy',mmap_mode='r') for k in ['base','clean','pulse','neutral','radial','tangent','early']+controls}
        rows.extend(score(files,ids,i) for i in range(32))
        print(m,off,flush=True)
    cap=json.loads((source/'ability.json').read_text())
    summary=analyze(rows,cap)
    obj=dict(summary=summary,rows=rows,capabilities=cap,cues=ids)
    (Path(out)/f'{m}.json').write_text(json.dumps(obj,sort_keys=True,indent=1,allow_nan=False)+'\n')
    print(m,summary['gate'],summary['arms']['pulse'])
if __name__=='__main__':main(*sys.argv[1:])

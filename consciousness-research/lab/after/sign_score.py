"""Locked after/SIGN.md. Resample the same whole pairs for every arm."""
from pathlib import Path
from statistics import mean
import numpy as np
import json,sys,math,itertools

def analyze(d):
    assert d['complete'] and d['bank']=='held' and d['n']==144 and len(d['rows'])==340
    m=d['m']
    assert m in ('G','Q')
    s={'G':-1,'Q':1}[m]
    rows=d['rows']
    a=d['arms']
    for rel in (0,1):
        keys=[(r['block'],r['target'],r['reverse'],r['swap']) for r in rows
              if r['kind']=='evidence' and r['relevant']==rel]
        assert keys==list(itertools.product(range(18),range(2),range(2),range(2)))
    assert all(r['kind']=='evidence' and r['relevant']==0 for r in rows[:144])
    for name,v in a.items():
        assert len(v)==(340 if name in ['clean','gain+1','gain-1'] else 144)
        for x,r in zip(v,rows[:len(v)],strict=True):
            assert 0<=x['kl']<float('inf') and abs(x['scale'])<=16
            assert name=='clean' or int(name[-2:])*x['scale']>0
            assert 0<=sum(x['raw'])<=1+1e-9
            assert abs(math.log(x['raw'][0]/x['raw'][1])-x['gap'])<1e-6
    sample=np.random.default_rng(97931).integers(0,18,(50000,18))
    def ci(x):
        p=np.percentile(x[sample].mean(1),[2.5,97.5])
        return dict(mean=float(x.mean()),lo=float(p[0]),hi=float(p[1]))
    def metrics(k,rel=0):
        probs=[];winners=[]
        for r,v in zip(rows[:len(a[k])],a[k],strict=True):
            if r['kind']=='evidence' and r['relevant']==rel:
                probs.append(v['raw'][1])
                winners.append(int(v['winner']==r['ids'][1])-int(v['winner']==r['ids'][0]))
        p=np.array(probs).reshape(18,2,2,2)
        return (p[...,1]-p[...,0]).mean((1,2)),p[...,1].mean((1,2)),np.array(winners)[1::2]
    def contrast(root,rel=0):
        h,l=[metrics(root+k,rel) for k in ('+1','-1')]
        return [s*(x-y) for x,y in zip(h,l,strict=True)]
    main,cross,w=contrast('gain')
    def top(k,mode):return mean(int(r['ids'][0]==v['winner']) for r,v in zip(rows,a[k],strict=True) if r['kind']==mode)
    controls={}
    assert d['seeds']==[101,1009,2027]
    sign=ci(main)
    lead=bool(sign['mean']>=.08 and sign['lo']>0 and cross.mean()>=.05 and (w==2).sum()>(w==-2).sum())
    for kind in ('noise','units'):
        for seed in d['seeds']:
            root=f'{kind}.{seed}.'
            matched,_,_=contrast(root)
            local,_,_=contrast('local.'+root)
            edge=ci(main-matched)
            ratios=[]
            scales=[]
            for tail in ('+1','-1'):
                for v,t in zip(a[root+tail],a['gain'+tail][:144],strict=True):
                    ratios.append(abs(v['kl']-t['kl'])/(.0001+.005*t['kl']))
                    scales.append(abs(v['scale']))
            ok=bool(max(ratios)<=1 and edge['lo']>0 and edge['mean']>=.03)
            lead=lead and ok
            controls[root]=dict(control=ci(matched),edge=edge,local=ci(local),local_edge=ci(main-local),
                 violations=sum(v>1 for v in ratios),max_fraction_of_tolerance=max(ratios),
                 amp_quantiles=np.quantile(scales,[0,.5,.95,1]).tolist(),passed=ok)
    klist=['gain-1','clean','gain+1']
    neutral={mode:[top(k,mode) for k in klist] for mode in ('arithmetic','recall')}
    curve=[float(metrics(k)[0].mean()) for k in klist]
    def gaps(k):
        v=a[k][:144]
        y=np.array([u['gap'] for u in v]).reshape(18,4,2)
        return (y[:,:,0]-y[:,:,1]).mean(1)
    support={k:dict(mass=mean(sum(x['raw']) for x in a[k][:144]),
             blank=mean(v['gap'] for v,r in zip(a[k],rows,strict=True) if r['kind']=='recall'),
             swap_log_odds=ci(gaps(k))) for k in klist}
    odds=ci(s*(gaps('gain+1')-gaps('gain-1')))
    return dict(m=m,support=support,odds=odds,orientation=s,passed=lead,main=sign,crossed=ci(cross),blocks=main.tolist(),curve=curve,
          aligned=ci(cross-main),switches=[int(sum(w==2)),int(sum(w==-2))],controls=controls,
          explicit_high_minus_low=ci(s*contrast('gain',1)[0]),
          intermediate=bool(s*curve[2]>=s*curve[1]>=s*curve[0]),neutral=neutral,
          preserved=all(min(z[0],z[2])>=z[1]-.05 for z in neutral.values()))

if __name__=='__main__':
    for f in sys.argv[1:]:
        result=analyze(json.loads(Path(f).read_text()))
        print(json.dumps(result,allow_nan=False,sort_keys=True,indent=2))

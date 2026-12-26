"""Development only, all recipes, gains and seeds retained."""
import csv,json,gzip,sys
from itertools import product
from pathlib import Path
import numpy as np
from interviews import pairs
from analyze import write

def score(folder,m,name='timing'):
    planned=None
    if name=='windows':
        from windows import windows
        planned=list(windows(m))
        assert len(planned)==80
    else:assert name=='timing'
    with gzip.open(folder/(m+'.'+name+'.txt.gz'),'rt') as f:
        head=json.loads(next(f))
        assert head['model']==m and head['rows']==[r for r in pairs(m) if r['id']%8 in [0,4]]
        seen=set()
        for j in range(70 if planned is None else len(planned)):
            ds=[json.loads(next(f)) for i in range(7)]
            rule=ds[0]['rule']
            assert all(d['rule']==rule for d in ds)
            if planned:assert rule==planned[j]
            assert tuple(rule) not in seen
            seen.add(tuple(rule))
            assert [d['arm'] for d in ds]==['pulse']+[k+str(s) for s in [37,173,5077] for k in ['units','noise']]
            for d in ['None','0.03','0.15']:
                def v(k):return np.array([r[d][k] for r in ds],dtype=float).reshape(7,48,2,2)
                if d!='None':assert np.max(abs(v('kl')-float(d)))<1e-6
                x=v('gain')
                h=v('h2')
                delta=x[:,:,:,0]-x[:,:,:,1]
                diff=delta.mean((1,2))
                s,t=x[0].mean((0,1))
                a,b=h[0].mean((0,1))
                im=diff[0]
                cmp=diff[0]-diff[1:].max()
                weakest=x[0,:,:,0].mean(0).min()
                bystem=delta[0].mean(0)
                merit=min(s,im,cmp,a,s+t,weakest,min(bystem))
                yield dict(model=m,band=rule[1],op=rule[2],gain=rule[3],dose=d,self=s,other=t,diff=im,
                     hself=a,hother=b,unit=diff[1::2].max(),noise=diff[2::2].max(),margin=cmp,
                     first=bystem[0],second=bystem[1],weak=weakest,
                     ordinary=delta[0,:24].mean(),episodes=delta[0,24:].mean(),
                     switched=v('changed')[0,:,:,0].sum(),alpha=np.median(v('alpha')[0]),
                     rawkl=v('kl')[0].mean(),merit=merit,
                     **{r['arm']:y for r,y in zip(ds[1:],diff[1:])},
                     **(dict(schedule=rule[0]) if planned else {}))
        assert json.loads(next(f))=={'complete':True} and not f.read().strip()

if __name__=='__main__':
    path=Path(sys.argv[1])
    name='windows' if '--windows' in sys.argv else 'timing'
    if name=='windows':sys.argv.remove('--windows')
    for m in sys.argv[2:] or ['H','R']:
        rows=list(score(path,m,name))
        write(rows,path/(m+'.'+name+'.csv'))
        ranked=sorted([r for r in rows if r['dose']!='None'],key=lambda r:-r['merit'])
        for r in ranked[:12]:
            print(m,r.get('schedule',''),r['band'],r['op'],r['gain'],r['dose'],*(round(r[k],4) for k in
                  ['merit','self','other','diff','hself','unit','noise','margin','weak','switched']))

"""Whole-domain uncertainty for comparisons on the remaining development rows."""
import json,gzip,sys
from pathlib import Path
import numpy as np
from analyze import bootstrap,write,arms
from interviews import pairs

def rate(tasks):
    parts=[]
    for pack in tasks:
        a=np.array(pack['answer'])
        parts.extend((a==pack['win']).reshape(-1,24).mean(1))
    assert len(parts)==9
    return np.array(parts)

def joint(pack):
    return np.array([np.array(p['winner'])==p['answer'] for p in pack]).reshape(5,3,16).all((0,1)).mean()

def result(m,folder,lock):
    spec=json.loads(lock.read_text())[m]
    draws=bootstrap()
    with gzip.open(folder/(m+'.validate.txt.gz'),'rt') as f:
        h=json.loads(next(f))
        assert h['spec']==spec
        assert h['rows']==[r for r in pairs(m) if r['id']%8 not in [0,4]]
        baseline=rate(h['tasks'])
        for rule in spec['rules']:
            records=[json.loads(next(f)) for a in arms(spec)]
            assert all(r['rule']==rule for r in records)
            assert [r['arm'] for r in records]==arms(spec)
            selected=records[0]
            for dose in spec['doses']:
                d=str(dose)
                def matrix(k):return np.array([r[d][k] for r in records]).reshape(7,24,6,2,2)
                assert abs(matrix('kl')-dose).max()<1e-6
                z=matrix('gain')
                diff=z[...,0]-z[...,1]
                base=diff[0]
                improvement=base-diff[1:]
                x,y=z[0,...,0],z[0,...,1]
                donor=x-np.array(selected['other'+d]).reshape(24,6,2,2)[...,0]
                hself=matrix('h2')[0,...,0]
                mean=improvement.mean((1,2,3))
                trials=np.stack([x,base,*improvement,hself,donor]).mean((2,3)).T
                boot=draws@trials
                low=np.quantile(boot,.025/16,axis=0)
                scores=np.array([rate(selected['tasks'][key])-baseline for key in ['raw',d]])
                raw=np.asarray(selected['None']['gain']).reshape(24,6,2,2)
                diagnostic=dict(raw_self=raw[...,0].mean(),raw_diff=(raw[...,0]-raw[...,1]).mean(),
                                median_alpha=np.median(matrix('alpha')[0])) if lock.name=='WINDOW_VALIDATION.json' else {}
                rank=min(x.mean(),base.mean(),mean.min(),hself.mean(),(x+y).mean(),
                         x.mean((0,1)).min(),base.mean((0,1)).min())
                yield dict(model=m,rule='/'.join(map(str,rule)),dose=dose,
                    self=x.mean(),other=y.mean(),diff=base.mean(),hself=hself.mean(),
                    unit=mean[::2].min(),noise=mean[1::2].min(),donor=donor.mean(),
                    low_self=low[0],low_diff=low[1],low_units=low[2:8:2].min(),
                    low_noise=low[3:8:2].min(),low_donor=low[-1],
                    first=base[...,0].mean(),second=base[...,1].mean(),
                    first_self=x[...,0].mean(),second_self=x[...,1].mean(),
                    base_min=baseline.min(),loss_raw=scores[0].min(),loss_matched=scores[1].min(),
                    base_reuse=joint(h['reuse']),reuse=joint(selected['reuse']),
                    switches=matrix('changed')[0,...,0].sum(),merit=rank,**diagnostic)
        assert json.loads(next(f))=={'complete':True} and not f.read().strip()

if __name__=='__main__':
    folder,lock=map(Path,sys.argv[1:3])
    for m in sys.argv[3:] or ['H','R']:
        rows=list(result(m,folder,lock))
        write(rows,folder/(m+'.validate.csv'))
        for r in sorted(rows,key=lambda r:-r['merit'])[:10]:
            print(m,r['rule'],r['dose'],*(round(r[k],4) for k in ['self','other','diff','unit','noise','hself','donor','low_units','loss_raw','reuse','merit']))

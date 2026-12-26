"""No seed selection. All 12 subset controls count in the stress test."""
import numpy as np
from pathlib import Path
import sys,json,gzip
from collections import defaultdict
from interviews import pairs
from transitions_plan import arms,rules,DOSES,UNIT,NOISE
from analyze import write,bootstrap

def read(path,m):
    index=defaultdict(list)
    with gzip.open(path/(m+'.events.txt.gz'),'rt') as f:
        h=json.loads(next(f))
        assert h['rows']==list(pairs(m)) and h['model']==m
        for j in [0,256,512]:
            assert json.loads(next(f))['offset']==j
            for rule in rules(m):
                for arm,_,_ in arms():
                    row=json.loads(next(f))
                    assert (row['rule'],row['arm'],row['offset'])==(rule,arm,j)
                    for dose in [None,*DOSES]:
                        d=row[str(dose)]
                        if dose:assert abs(np.asarray(d['kl'])-dose).max()<1.e-6
                        v=np.asarray([d[k] for k in ('gain','h2','changed','kl','alpha')])
                        assert v.shape==(5,256) and np.isfinite(v).all()
                        index[tuple(rule),arm,dose].append(v)
        assert json.loads(next(f))=={'complete':True} and not f.read().strip()
    return {k:np.concatenate(v,axis=1).reshape(5,24,8,2,2) for k,v in index.items()}

def compare(path,m):
    data=read(path,m)
    draw=bootstrap()
    for rule in rules(m):
        def matrix(dose):return np.stack([data[tuple(rule),a,dose] for a,_,_ in arms()])
        raw=matrix(None)
        for dose in DOSES:
            panel=matrix(dose)
            x,y=panel[0,0,...,0],panel[0,0,...,1]
            delta=panel[:,0,...,0]-panel[:,0,...,1]
            margin=delta[0]-delta[1:]
            v=margin.mean((1,2,3))
            unit=v[:len(UNIT)]
            noise=v[len(UNIT):]
            sel=margin.mean((2,3))
            # The weakest observed contrast and fraction of comparisons crossing .005.
            ix=sel.mean(1).argmin()
            lo=np.quantile(draw@sel[ix],.025/16)
            rawx=raw[0,0,...,0]
            rawy=raw[0,0,...,1]
            h=panel[0,1,...,0].mean()
            metric=min(x.mean(),(x-y).mean(),x.mean((0,1)).min(),(x-y).mean((0,1)).min(),
                       h,(x+y).mean(),rawx.mean(),(rawx-rawy).mean(),np.sort(unit)[1],min(noise))
            yield dict(model=m,rule=':'.join(map(str,rule)),dose=dose,
                self=x.mean(),other=y.mean(),diff=(x-y).mean(),self_h2=h,first=(x-y)[...,0].mean(),
                second=(x-y)[...,1].mean(),weak_self=x.mean((0,1)).min(),weak_unit=unit.min(),
                second_worst=np.sort(unit)[1],median_unit=np.median(unit),weak_noise=noise.min(),
                clears=int((unit>=.005).sum()),loses=int((unit<=0).sum()),low_weak=lo,merit=metric,
                unscaled_self=rawx.mean(),unscaled_other=rawy.mean(),raw_kl=raw[0,3].mean(),
                median_alpha=np.median(panel[0,4]),switches=int(panel[0,2,...,0].sum()),
                **{a:z for (a,_,_),z in zip(list(arms())[1:],v,strict=True)})
if __name__=='__main__':
    path=Path(sys.argv[1])
    for m in sys.argv[2:]:
        rows=list(compare(path,m))
        write(rows,path/(m+'.events.csv'))
        for r in sorted(rows,key=lambda r:-r['merit'])[:10]:
            print(m,r['rule'],r['dose'],r['clears'],*(round(r[k],4) for k in
                  ['merit','self','other','diff','second','weak_unit','second_worst','weak_noise','raw_kl']))

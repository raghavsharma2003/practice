"""Preserve pairing across clocks. Show unscaled exposure as well as matched outcomes."""
from pathlib import Path
import gzip,json,sys
import numpy as np
from windows import windows
from analyze import bootstrap,write

def entries(path,m):
    with gzip.open(path,'rt') as f:
        head=json.loads(next(f))
        data={}
        for row in map(json.loads,f):
            if row.get('complete'):
                assert not f.read().strip()
                break
            key=tuple(row['rule'])+(row['arm'],)
            assert key not in data
            data[key]=row
        else:raise AssertionError('incomplete')
    assert head['model']==m
    return head,data

def summary(folder,m):
    h1,a=entries(folder/(m+'.timing.txt.gz'),m)
    h2,b=entries(folder/(m+'.windows.txt.gz'),m)
    assert h1==h2
    overlap=set(a)&set(b)
    assert len(overlap)==42
    assert all(a[k]==b[k] for k in overlap)
    clocks=['phase','past1','past4','past8','last']
    controls=list(dict.fromkeys(k[-1] for k in b))
    assert controls[0]=='pulse' and len(controls)==7
    plans=[r[1:] for r in windows(m) if r[0]=='phase']
    draws=bootstrap()
    print(m,'exact repeats',len(overlap))
    for dose in ['None','0.03','0.15']:
        view=lambda d:np.asarray(d,dtype=float).reshape(24,2,2,2)
        def field(key):
            return np.asarray([[[view(b[clock,*rule,arm][dose][key]) for rule in plans]
                     for arm in controls] for clock in clocks])
        gains=field('gain')
        raw_alpha=field('alpha')
        kl=field('kl')
        if dose!='None':assert abs(kl-float(dose)).max()<1.e-6
        # Use one score per topic for each arm, clock and opening. Average recipes within topic.
        ds=gains[...,0]-gains[...,1]
        interaction=ds.mean((2,4))
        for arm,name in enumerate(controls):
            delta=interaction[:,arm]
            x,y=delta[...,0],delta[...,1]
            measures=dict(first=x,second=y,opening=x-y,second_minus_full=y-y[0],
                          opening_minus_full=(x-y)-(x[0]-y[0]))
            for key,val in measures.items():
                lo,hi=np.quantile(draws@val.T,[.025,.975],axis=0)
                for j,mode in enumerate(clocks):
                    yield dict(model=m,dose=dose,arm=name,metric=key,schedule=mode,
                        value=val[j].mean(),low=lo[j],high=hi[j],
                        kl=kl[j,arm].mean(),median_alpha=np.median(raw_alpha[j,arm]))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    for m in sys.argv[2:]:
        out=list(summary(folder,m))
        write(out,folder/(m+'.withdrawal.csv'))
        for row in out:
            if row['arm']=='pulse' and row['schedule'] in ('past1','last') and row['metric'] in ('opening_minus_full','second_minus_full'):
                print(row['dose'],row['schedule'],row['metric'],*(round(row[k],4) for k in ['value','low','high','kl','median_alpha']))

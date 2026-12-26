"""Descriptive change when opening with 'I' versus 'Well, I'. Same paired topics."""
from pathlib import Path
import numpy as np
import sys,csv
from analyze import bootstrap,write

def summaries(folder,m):
    ix=bootstrap()
    with (folder/(m+'.trials.csv')).open() as f:
        rows=list(csv.DictReader(f))
    for form in ['plain','chat','directory']:
        sub=[r for r in rows if r['form']==form]
        for a in dict.fromkeys(r['arm'] for r in sub):
            samples=[r for r in sub if r['arm']==a]
            for field in (['gain','raw_gain','h2','don','don_change','donor_gain'] if a=='pulse' else ['gain','raw_gain','h2']):
                x=np.array([float(r[field]) for r in samples]).reshape(24,8,2,2)
                d=x[...,0]-x[...,1]
                e=d[...,0]-d[...,1]
                lo,hi=np.quantile(ix@e.mean(1),[.025,.975])
                yield dict(m=m,form=form,arm=a,metric=field,
                    first=d[...,0].mean(),well=d[...,1].mean(),delta=e.mean(),low=lo,high=hi)

if __name__=='__main__':
    folder=Path(sys.argv[1])
    for m in sys.argv[2:] or ['H','R']:
        results=list(summaries(folder,m))
        write(results,folder/(m+'.openings.csv'))
        for r in results:
            if r['metric']=='gain':
                print(m,r['form'],r['arm'],*(round(r[k],5) for k in ['first','well','delta','low','high']))

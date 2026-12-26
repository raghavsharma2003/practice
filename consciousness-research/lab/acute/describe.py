"""Descriptive inspection on development items. No inferential claims."""
import sys,json,csv,gzip
from pathlib import Path
import numpy as np

def read(path):
    f=gzip.open(path,'rt') if path.suffix=='.gz' else path.open()
    with f:
        head=json.loads(next(f))
        rows=[json.loads(line) for line in f]
    assert rows.pop()=={'complete':True} and len(rows)==100
    assert len(set(tuple(r['rule']) for r in rows))==len(rows)
    return head,rows

def table(path):
    head,rows=read(path)
    n=len(head['rows'])
    for style in ['plain','chat']:
        ix=[i for i,r in enumerate(head['rows']) if r['style']==style]
        def values(v):
            a=np.asarray(v,dtype=float)
            assert len(a)==n and np.isfinite(a).all()
            return a[ix].reshape(-1,2)
        for r in rows:
            for measure in ['raw','0.03','0.15']:
                one=r[measure]
                gain,h2,dose,hit,changed=[values(one[k]) for k in ['gain','h2','kl','correct','changed']]
                if measure!='raw':assert np.max(abs(dose-float(measure)))<1e-6
                a=values(one.get('alpha',[1.]*n))
                diff=gain[:,0]-gain[:,1]
                x,y=gain.mean(0)
                yield dict(m=head['model'],style=style,dose=measure,
                    rule='/'.join(map(str,r['rule'])),self=x,other=y,diff=x-y,
                    hself=h2[:,0].mean(),hother=h2[:,1].mean(),
                    new_winner=changed[:,0].mean(),agree=hit[:,0].mean(),
                    more=np.mean(diff>0),less=np.mean(diff<0),ties=np.sum(values(one['tie'])),
                    kl1=dose[:,0].mean(),kl2=dose[:,1].mean(),
                    amin=a.min(),median=np.median(a),amax=a.max(),
                    room1=(values(head['bound'])-values(head['start']))[:,0].mean(),
                    room2=(values(head['bound'])-values(head['start']))[:,1].mean(),
                    first=diff[:12].mean(),last=diff[12:].mean(),
                    meets=int(x>0 and x-y>=.005 and h2[:,0].mean()>0))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    for m in sys.argv[2:] or ['H','R']:
        p=folder/(m+'.screen.txt')
        if not p.exists():p=Path(str(p)+'.gz')
        rows=list(table(p))
        with (folder/(m+'.screen.csv')).open('w') as f:
            out=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
        for style in ['plain','chat']:
            for dose in ['raw','0.03','0.15']:
                sub=[r for r in rows if r['style']==style and r['dose']==dose]
                ok=[r for r in sub if r['meets']]
                print(m,style,dose,len(ok),'room',*[round(sub[0][k],4) for k in ('room1','room2')])
                for r in sorted(ok or sub,key=lambda r:-min(r['diff'],r['self'],r['hself']))[:5]:
                    print(r['rule'],*(f"{r[k]:.4f}" for k in ('self','other','diff','hself','hother','first','last','median')))

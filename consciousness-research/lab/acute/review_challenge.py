"""Development diagnostics. Treat all templates, donors and doses as exploratory."""
import sys,csv,json,gzip
from pathlib import Path
import numpy as np
def ability(x):
    wins=np.array(x['win'])==np.array(x['answer'])
    return wins.reshape(-1,24).mean(1)

def summary(path):
    with gzip.open(path,'rt') as f:
        header=json.loads(next(f))
        base=[json.loads(next(f)) for _ in range(4)]
        original=np.concatenate([ability(x['original']) for x in base])
        print('clean capability fractions',original.round(3))
        arms=[json.loads(line) for line in f]
    assert arms.pop()=={'complete':True}
    assert len(arms)%7==0
    for i in range(0,len(arms),7):
        group=arms[i:i+7]
        r=group[0]
        assert all(z['rule']==r['rule'] for z in group)
        assert [(z['control'],z['seed']) for z in group]==[(None,0)]+[(k,s) for s in (23,67,203) for k in ['units','noise']]
        for d in ['0.03','0.15']:
            for z in group:
                for k in [d,'cross'+d]:assert np.max(abs(np.asarray(z[k]['kl'])-float(d)))<1e-6
            changed=np.concatenate([ability(x[d]) for x in r['ability']])
            for style,subset,ix,start in [('plain','all',slice(0,48),0),('plain','experience',slice(0,24),0),
                                          ('chat','all',slice(48,None),5),('chat','experience',slice(48,72),5)]:
                def v(a,k='gain',dose=d):return np.array(a[dose][k])[ix].reshape(-1,2)
                gain=v(r)
                x,y=gain.mean(0)
                cross=v(r,dose='cross'+d)
                controls=np.array([(v(z)[:,0]-v(z)[:,1]).mean() for z in group[1:]])
                h,t=v(r,'h2').mean(0)
                margin=x-y-controls.max()
                donor=x-cross[:,0].mean()
                yield dict(m=header['model'],style=style,subset=subset,dose=d,
                  rule='/'.join(map(str,r['rule'])),self=x,other=y,diff=x-y,hself=h,hother=t,
                  donor=donor,exchange=x-y-(cross[:,0]-cross[:,1]).mean(),
                  switched=v(r,'changed')[:,0].sum(),wins=(gain[:,0]>gain[:,1]).sum(),
                  strong_unit=controls[::2].max(),strong_noise=controls[1::2].max(),margin=margin,
                  worst=(changed-original)[start:start+5].min(),clean=original[start:start+5].min(),
                  alpha=np.median(v(r,'alpha')),merit=min(x,x-y,margin,h,donor))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    for m in sys.argv[2:] or ['H','R']:
        rows=list(summary(folder/(m+'.challenge.txt.gz')))
        with (folder/(m+'.challenge.csv')).open('w') as f:
            out=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
        for style in ['plain','chat']:
            for subset in ['all','experience']:
                sub=[r for r in rows if r['style']==style and r['subset']==subset]
                print(m,style,subset)
                for r in sorted(sub,key=lambda r:-r['merit'])[:5]:
                    print(r['rule'],r['dose'],*(f"{r[k]:.4f}" for k in ('self','other','diff','hself','donor','margin','worst')))

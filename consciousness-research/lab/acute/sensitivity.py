"""Decompose the entire paired outcome. Use the same bootstrap indices for every arm."""
from pathlib import Path
import numpy as np,csv,sys,json
from analyze import bootstrap,write,arms

def inspect(folder,m,spec):
    with (folder/(m+'.trials.csv')).open() as f:trials=list(csv.DictReader(f))
    ix=bootstrap(spec.get('bank'))
    for form in spec['forms']:
        data=[r for r in trials if r['form']==form]
        for arm in arms(spec) if form=='plain' else ['pulse']:
            rows=[r for r in data if r['arm']==arm]
            def val(k):return np.array([float(r[k]) for r in rows]).reshape(ix.shape[1],8,2,2)
            gain=val('gain')
            room=val('room')
            frac=gain.mean((0,1,2))/room.mean((0,1,2))
            fr_boot=(ix@gain.mean((1,2)))/(ix@room.mean((1,2)))
            a=val('alpha')
            lo,hi=np.quantile(fr_boot[:,0]-fr_boot[:,1],[.025,.975])
            exact=val('target')
            start=val('before')
            after=val('after')
            for role in (0,1):
                def count(x):return int(x[...,role].sum())
                def mean(x):return x[...,role].mean()
                yield dict(m=m,form=form,arm=arm,role=['self','other'][role],
                           room=mean(room),gain=mean(gain),fraction=frac[role],
                           fraction_diff=frac[0]-frac[1],lo=lo,hi=hi,h2=mean(val('h2')),
                           new_base_hits=count((start!=exact)&(after==exact)),
                           lost_base_hits=count((start==exact)&(after!=exact)),
                           base_before=count(start==exact),base_after=count(after==exact),
                           switches=count(after!=start),ties=count(val('tie')),n=ix.shape[1]*16,
                           a_min=a[...,role].min(),a_max=a[...,role].max(),median=np.median(a[...,role]),
                           extrapolated=mean(a>1),p95=np.quantile(a[...,role],.95),
                           unscaled=mean(val('raw_gain')),unscaled_h2=mean(val('raw_h2')),
                           median_raw_kl=np.median(val('raw_kl')[...,role]),calibrated=mean(val('kl')))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    spec=json.loads(Path(sys.argv[2]).read_text())
    for m in sys.argv[3:] or ['H','R']:
        data=list(inspect(folder,m,spec[m]))
        write(data,folder/(m+'.sensitivity.csv'))
        for r in data:
            if r['arm']=='pulse':print(r['m'],r['form'],r['role'],*(f"{r[k]:.4f}" for k in ['gain','fraction','fraction_diff','h2','base_before','base_after','switches','a_max']))

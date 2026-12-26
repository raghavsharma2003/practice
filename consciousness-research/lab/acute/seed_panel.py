"""Compare to each realized arm and the distribution of 64 seeds, without selecting draws."""
import gzip,json,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from point_stats import summary
from analyze import write

def read(folder,m):
    with gzip.open(folder/(m+'.point.txt.gz'),'rt') as f:
        header=json.loads(next(f))
        spec=json.loads(Path('SEED_PANEL.json').read_text())[m]
        assert header['model']==m and header['spec']==spec
        for cell in spec['conditions']:
            for arm in spec['arms']:
                r=json.loads(next(f))
                assert (r['cell'],r['arm'])==(cell,arm)
                for scale in ['raw','matched']:yield summary(header,r,scale)
        assert json.loads(next(f))==dict(complete=True) and not f.read().strip()

def compare(rows):
    results=defaultdict(list)
    for r in rows:
        key=r['window'],r['scale'],r['control']
        results[key].append([r['flip'],r['hit'],r['gain'],r['gain']-r['gain_name'],r['rest'],r['decoy']-r['decoy_name']])
    for (window,scale,group),v in results.items():
        if group in ('lag_1','reverse_1'):continue
        pulse=np.array(results[window,scale,'lag_1'][0])
        u=np.array(v)
        assert len(u)==64
        for j,key in enumerate(('flip','hit','gain','interaction','rest','decoy_interaction')):
            x=u[:,j]
            p=pulse[j]
            yield dict(window=window,scale=scale,control=group,metric=key,pulse=p,mean=x.mean(),
                       gap=p-x.mean(),median=np.median(x),sd=x.std(ddof=1),q95=np.quantile(x,.95),
                       maximum=x.max(),losses=int((x>p).sum()),ties=int((x==p).sum()),
                       tenth_clear=int((x<=p-.1).sum()) if key=='flip' else '')

if __name__=='__main__':
    folder=Path('outputs/seed_panel')
    for m in sys.argv[1:]:
        data=list(read(folder,m))
        write(data,folder/(m+'.arms.csv'))
        table=list(compare(data))
        write(table,folder/(m+'.ranks.csv'))
        for row in table:
            if row['metric']=='flip':
                print(m,row['window'],row['scale'],row['control'],row['losses'],row['ties'],
                      *(round(row[k],3) for k in ('pulse','gap','q95','maximum')))

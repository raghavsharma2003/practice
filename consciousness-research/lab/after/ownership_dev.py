"""The common assignment shift is different from role discrimination."""
from pathlib import Path
from statistics import mean
from math import exp
import json,sys

def inspect(d):
    for k in ('ordinary','weak','ordinary-fixed','weak-fixed','ordinary-menu','noise','units'):
        a=d['conditions'][k]
        rows=d['rows']
        err=[[],[]];shift=[[],[]];delta=[[],[]];winners=[[],[]]
        for w in (0,1):
            for key,v in a[str(w)]['exposure'].items():
                role=rows[int(key)]['role']
                err[role].append(1/(1+exp(v['gap']*(-1)**(w^role))))
        for i,r in enumerate(rows):
            if r['kind']!='transfer':continue
            role=r['role']
            l,h=[a[str(w)]['values'][i] for w in (0,1)]
            wins=[l['winner'],h['winner']]
            winners[role].append(int(wins==r['ids'])-int(wins==r['ids'][::-1]))
            shift[role].append(l['gap']-h['gap'])
            delta[role].append((l['raw'][0]-l['raw'][1]-h['raw'][0]+h['raw'][1])/2)
        print(k,'errors, shifts, common preference, switches',
            *[round(mean(v),5) for v in err+shift+delta],*[sum(v) for v in winners])
if __name__=='__main__':
    for path in sys.argv[1:]:
        print(Path(path).name)
        inspect(json.loads(Path(path).read_text()))

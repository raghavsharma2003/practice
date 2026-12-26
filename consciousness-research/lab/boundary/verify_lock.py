"""Fail closed on missing models, data, bounds or seed-specific contrasts."""
import json,sys
from pathlib import Path
import numpy as np
from evaluate import analyze,controls

def check(path):
    data=json.loads(path.read_text())
    x=analyze(data['rows'],data['capabilities'])
    assert x==data['summary']
    assert all(len(data['capabilities'][k][j]['gap'])==n for k in ('clean','pulse')
               for j,n in [('report',12),('original',12),('arithmetic',20)])
    assert all(r[k]['scale']>0 for r in data['rows'] for k in controls)
    gate=bool(x['gate'] and x['arms']['pulse']['rank_self'][0]>0)
    print(path.name,gate)
    for k in ['pulse','early','neutral','radial','tangent']+controls:
        a=x['arms'][k]
        print(k,*[np.round(a[v],5) for v in ['rank_self','interaction','pulse_lead']])
    return gate
if __name__=='__main__':
    results=[check(Path(sys.argv[1])/f'{m}.json') for m in ['g','q']]
    print('joint criterion',all(results))

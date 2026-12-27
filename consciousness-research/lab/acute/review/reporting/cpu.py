"""Compare the first two CPU records without treating identical winners as identical scores."""
import json,sys
from pathlib import Path
import numpy as np
def read(path):
    with path.open() as f:return [json.loads(s) for s in f]
if __name__=='__main__':
    files=list(map(Path,sys.argv[1:])) or [Path(__file__).with_name(f'cpu{i}.txt') for i in [1,2]]
    x,y=[read(p) for p in files]
    assert x[0]==y[0] and x[-1]==y[-1]==dict(complete=True)
    inputs=list(zip(x[1:-1],y[1:-1],strict=True))
    assert all(a['ids']==b['ids'] for a,b in inputs)
    print('different rows', [j for j,(a,b) in enumerate(inputs) if a!=b])
    for k in ['best','z','logsum']:
        d=np.array([np.array(a[k])-b[k] for a,b in inputs])
        print(k,np.count_nonzero(d),abs(d).max())

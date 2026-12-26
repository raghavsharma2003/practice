"""Check displacement arithmetic and both sides of the all-ray contrast on actual logits."""
from pathlib import Path
import sys,json
import numpy as np
from analyze import random

def diff(a,b):
    d=a-b
    t=d-a
    error=(a-(d-t))-(b+t)
    return d,np.count_nonzero(error)

def run(m,root,out):
    path=Path(root)/m
    rows=json.loads((Path(out)/f'{m}.rays.json').read_text())['controls']
    blocks=json.loads((Path(out)/f'{m}.triangle.json').read_text())['blocks']
    observed=np.array([[r['keys']['raw'][1] for r in b['rows'][:6]] for b in blocks])
    count=dict(delta=0,centered_delta=0,centered_intercept=0,total=0)
    for off in range(0,16,4):
        c=np.load(path/f'clean-{off}.npy',mmap_mode='r')
        for arm in random:
            z=np.load(path/f'{arm}-{off}.npy',mmap_mode='r')
            for j in range(4):
                for l in range(6):
                    i=blocks[off+j]['ids'][l][1]
                    x,y=c[j,l].astype(float),z[j,l].astype(float)
                    d,e=diff(y,x)
                    count['delta']+=int(e)
                    count['centered_delta']+=int(diff(d,d[i])[1])
                    count['centered_intercept']+=int(diff(x,x[i])[1])
                    count['total']+=len(x)
    low,high=np.array([[[a,b] for a,b,_ in rows[k]['rows']] for k in random]).transpose(2,0,1)
    ix=np.random.default_rng(17712).integers(16,size=(20000,16))
    def advantage(v):
        a=(observed-v.max(0).reshape(16,6)).mean(1)
        return [a.mean(),*np.quantile(a[ix].mean(1),[.025,.975])]
    answer=dict(arithmetic=count,width=(high-low).max(),versus_attainable=advantage(low),
                versus_upper=advantage(high),fixed_pass=all(r['lead'][0]>=.10 and r['lead'][1]>0 for r in rows.values()))
    print(m,answer)
    (Path(out)/f'{m}.ray-check.json').write_text(json.dumps(answer,indent=1,sort_keys=True)+'\n')
if __name__=='__main__':
    assert diff(np.array([1.]),np.array([2.**-60]))[1]==1
    run(*sys.argv[1:])

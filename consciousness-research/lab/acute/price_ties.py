"""Look for the blind referee's two tie counterexamples on the stored rival path."""
from pathlib import Path
import gzip,sys,json
import numpy as np

def inspect(m):
    rows=[]
    with gzip.open(f'outputs/price/{m}.price.txt.gz','rt') as f:
        for line in f:
            x=json.loads(line)
            if 'rival' not in x:continue
            r=x['rival']
            u,v,i,j,t,c,d=[np.asarray(r[k]) for k in ('top','next','winner','second','tilt','choices','threshold')]
            gap=np.log(u/v)
            switch=(t>gap)|((t==gap)&(j<i))
            levels=np.outer([.25,1.,4.],x['reports'][0]['raw'])
            rows.append(np.stack((abs(levels-d),abs(t-gap),np.where(switch,j,i)!=c)))
    v=np.concatenate(rows,2)
    assert v.shape==(3,3,1536)
    print(m,'decisions',v[0].size,'min |KL-d|',v[0].min(),'min |tilt-gap|',v[1].min(),'mismatches',int(v[2].sum()))
    assert v[0].min()>1e-12 and v[1].min()>1e-12 and not v[2].any()

if __name__=='__main__':
    for m in sys.argv[1:]:inspect(m)

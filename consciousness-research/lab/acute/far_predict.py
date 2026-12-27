"""New masks under the original gradient experiment. Compare every retained calibration seed."""
import sys
from pathlib import Path
import numpy as np
from tangent import OLD,assessment,GROUPS,REGIONS
from tangent_stats import predict
from analyze import write

FRESH=tuple(range(112001,112065))
ROOT=Path('outputs/far_predict')

def read(m,root=ROOT):
    n=len(FRESH) if m in 'HR' else 2
    with np.load(root/(m+'.tangent.npz'),allow_pickle=False) as f:
        d=dict(f)
    seeds=OLD+FRESH if n>2 else OLD[:2]+FRESH[:2]
    assert tuple(d['seeds'])==seeds and d['projections'].shape[-1]==len(seeds)
    assert tuple(d['groups'])==GROUPS and tuple(d['regions'])==REGIONS
    if n>2:
        with np.load('outputs/tangent/'+m+'.tangent.npz',allow_pickle=False) as orig:
            for k in ['decisions','coeff','gap','layers','groups','regions']:
                assert np.array_equal(orig[k],d[k]),k
            assert np.array_equal(orig['seeds'][:64],d['seeds'][:64])
            err=abs(d['projections'][...,:64]-orig['projections'][...,:64])
            print('old masks',m,'max deviation',err.max())
            np.testing.assert_allclose(err,0.,atol=2.e-5,rtol=0)
    forecast={(r['seed'],r['group']):r['forecast'] for r in predict(d) if r['window']=='both'}
    for key,index in [('sign',0),('sparse',2)]:
        y=d['projections'][index,:,:,-n:].sum(0)
        a,b=y[::2].mean(0),y[1::2].mean(0)
        x=a-b
        assert np.allclose(x,[forecast[s,key] for s in FRESH[:n]],rtol=0,atol=1e-11)
        for s,u,v,z in zip(FRESH[:n],a,b,x,strict=True):
            yield dict(group=key,seed=s,self=u,named=v,shared=(u+v)/2,forecast=z)

if __name__=='__main__':
    m,action=sys.argv[1:3]
    root=Path(sys.argv[3]) if len(sys.argv)>3 else ROOT
    if action=='compute':assessment(m,root,pending=FRESH,check_all=True)
    else:
        assert action=='table'
        table=list(read(m,root))
        print(m,len(table))
        write(table,root/(m+'.far.csv'))

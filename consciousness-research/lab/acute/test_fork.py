"""Local masks and physical clock. Changing the query must leave the prompt intact."""
import torch,json,sys
from pathlib import Path
from timing import mask_change
from fork_plan import grid

def check():
    torch.manual_seed(1245)
    d=torch.randn(6,41,1024)
    d[:,0]=0
    for seed in [19501,19502,19503]:
        def f(kind,x):return mask_change(x,seed,11,0,kind+'_8')
        lag=f('lag',d)
        assert torch.equal(lag,mask_change(d,seed,11,0,'units'))
        for g in ['lag','reverse','sign','gauss']:
            z=f(g,d)
            assert torch.equal(z!=0,lag!=0)
            assert torch.allclose(z.norm(dim=-1),d.norm(dim=-1),rtol=1.e-4)
            assert torch.allclose(z[:,:20],f(g,d[:,:20]))
            if g=='reverse':assert torch.equal(z,-lag)
            if g=='sign':assert torch.equal(abs(z),abs(lag))
    print('PASS exact mask, local norm, reverse, sign and prefix checks')

def smoke(path):
    with path.open() as f:h,c,t,end=map(json.loads,f)
    assert end==dict(complete=True)
    for v in (c,t):
        print(v['arm'],'max change without swap',max(max(g['change']) for g in v['probes'] if not g['swap']))
        print('min change with swap',min(min(g['change']) for g in v['probes'] if g['swap']))
        for g in v['probes']:
            assert all((x>0)==g['swap'] for x in g['change'])
    print('PASS exact state at branch and positive internal transplant response')

if __name__=='__main__':
    check()
    for p in sys.argv[1:]:smoke(Path(p))

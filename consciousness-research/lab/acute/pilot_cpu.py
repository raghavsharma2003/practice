"""Single-batch hook integration check on the 1B and 2B checkpoints."""
import torch
from items import develop
from model import inputs,load,run
from operators import intervene
from measure import scale,Gauge

@torch.inference_mode()
def test(m):
    model=load(m,1,'cpu')
    data=list(develop(m))[:4]
    _,b,_=inputs(m,data,'cpu')
    clean=run(model,m,b)
    for site in ('route','mlp'):
        rule=(site,'early','mix',.12)
        for control in (None,'units','noise'):
            z=run(model,m,b,rule,control,23)
            assert torch.isfinite(z).all()
            y,a=scale(clean,z,.03)
            assert (a>0).all()
            print(m,site,control,'OK',flush=True)
    assert torch.equal(clean,run(model,m,b))

if __name__=='__main__':
    import sys
    for m in sys.argv[1:]:test(m)

"""Executable synthetic checks. No GPU, model weights or cloud access."""
import numpy as np
import torch
from scipy.special import softmax
from measure import Gauge,scale
from archive import record,crossed
from operators import delta
from check import unit

def test_record():
    rng=np.random.default_rng(196)
    # Deliberate ties, and a partial final vocabulary block.
    base,c,z=rng.normal(size=(3,8,17000))
    z[0,:47]=12
    g=Gauge(torch.tensor(base),torch.tensor(c))
    for d in [None,.03,.15]:
        row=record(g,torch.tensor(z),d)
        a=np.array(row['alpha'])
        q=c+(z-c)*a[:,None] if d else z
        p=softmax(c,axis=1)
        y=softmax(q,axis=1)
        b=softmax(base,axis=1)
        assert np.array_equal(np.argsort(-q,kind='stable')[:,:32],row['ids'])
        assert np.allclose(np.take_along_axis(b,np.array(row['ids']),axis=1),row['target'])
        assert np.allclose(np.sum(row['bc'],axis=1),np.sqrt(y*b).sum(1))
        kl=(p*np.log(p/y)).sum(1)
        assert np.allclose(kl,np.sum(row['kl'],axis=1))
        if d:assert max(abs(kl-d))<1e-6
    assert np.allclose(crossed(g,crossed(g,torch.tensor(z))).numpy(),z)

def test_linear_head():
    rng=np.random.default_rng(2011)
    h,k=[torch.tensor(x) for x in rng.normal(size=(2,64,96))]
    head=torch.tensor(rng.normal(size=(2560,96))*.05)
    c,z=h@head.T,k@head.T
    for d in [.03,.15]:
        y,a=scale(c,z,d)
        applied=(h+a[:,None]*(k-h))@head.T
        assert (y-applied).abs().max()<1e-12
        assert torch.equal(y.topk(32).indices,applied.topk(32).indices)

def test_role_independent():
    # The two recipients have identical clean predictions and one logit shift.
    # The target is different. Native interaction alone can certify this trick.
    x=torch.linspace(-4.,-9.,64,dtype=torch.float64).repeat(2,1)
    x[:,:2]=torch.tensor([1.,1.1])
    b=x.clone()
    b[0,:2]=torch.tensor([2.,0.])
    b[1,:2]=torch.tensor([1.,1.])
    z=x.clone()
    z[:,0]+=.5
    g=Gauge(b,x)
    s=g.stats(scale(x,z,.03)[0])
    assert s['gain'][0]>.005 and abs(s['gain'][1])<1e-10 and s['h2'][0]>0
    assert torch.allclose(crossed(g,z),z)

if __name__=='__main__':
    unit()
    test_record()
    test_linear_head()
    test_role_independent()
    print('OK independent rank, tape, dose, crossing and common-direction counterexample')

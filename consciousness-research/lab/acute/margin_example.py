"""One common, arbitrarily small direction can induce a rank interaction after matching."""
import torch
from measure import Gauge,scale

def fake(p):
    a=torch.full((len(p),64),-70.,dtype=torch.double)-torch.arange(64)
    q=torch.tensor(p,dtype=torch.double)
    a[:,0],a[:,1]=q.log(),(1-q).log()
    return a

def test():
    x=fake([.45,.8])
    b=fake([.7,.8])
    ref=Gauge(b,x)
    common=torch.zeros_like(x)
    common[:,0]=.0001
    matched,alpha=scale(x,x+common,.02)
    result=ref.stats(matched)
    assert ref.stats(x+common)['gain'].abs().max()==0
    assert torch.max(abs(result['kl']-.02))<1.e-6
    assert result['changed'].tolist()==[True,False] and result['h2'][0]>0
    assert torch.max(abs(result['gain']-torch.tensor([.1,0.])))<1.e-7
    assert torch.equal(common.flip(0),common)
    print('matched gain',result['gain'].tolist(),'multipliers',alpha.tolist())

    # A positive Shapley response entirely from the crossed reference.
    c=fake([.5,.5])
    c[:,:3]=torch.tensor([[-.001,-.0005,0.],[2.,1.,0.]])
    y=fake([.5,.5])
    y[:,:3]=torch.tensor([[.45,.45,.10],[.60,.30,.10]],dtype=y.dtype).log()
    d=torch.zeros_like(c)
    d[:,:3]=torch.tensor([[2.,1.,0.],[1.,2.,0.]])
    import numpy as np
    from itertools import product
    from attribution import shapley
    cells={}
    for i,j,k in product(range(2),repeat=3):
        row=c[1-i:2-i]
        endpoint=scale(row,row+d[1-k],.001)[0]
        val=Gauge(y[1-j:2-j],row).stats(endpoint)['gain'].item()
        cells[i,j,k]=np.array([val,val])
    s=shapley(cells)[:,0]
    assert abs(s[2]-.0125)<1.e-8
    for i in (0,1):assert np.array_equal(cells[i,i,0],cells[i,i,1])
    print('total',float(s.sum()),'response',float(s[2]),'no change on either own reference')

if __name__=='__main__':test()

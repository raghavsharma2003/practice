"""Local identity, including the degenerate all-zero and excluded-coordinate cases."""
import torch
from timing import mask_change

def test():
    torch.manual_seed(44177)
    for dtype in [torch.float32,torch.float64]:
        d=torch.randn(4,15,502,dtype=dtype)
        d[0,:]=0
        d[1,:,1:]=0
        for seed in [137,1543,6067]:
            s,r,a=[mask_change(d,seed,4,0,k) for k in ['units','reflect','dilute']]
            assert torch.equal(s,mask_change(d,seed,4,112,'units'))
            assert torch.allclose((s+r)/2,a,atol=1.e-6)
            assert torch.allclose(((s-a)*d).sum(2),torch.zeros_like(d[...,0]),atol=1.e-4)
            assert torch.allclose(r.norm(dim=2),s.norm(dim=2),atol=1.e-5)
            assert torch.allclose(r[2:].norm(dim=2),d[2:].norm(dim=2),atol=1.e-5)
            assert torch.allclose((r*d).sum(2),(s*d).sum(2),atol=1.e-4)
            assert torch.equal((r==0).all(2),(s==0).all(2))
            v=torch.randn(502,19,dtype=dtype)
            assert torch.allclose((s@v+r@v)/2,a@v,atol=4.e-5)
    print('PASS local reflection, dilution, pairing, zero cases and affine propagation')

if __name__=='__main__':test()

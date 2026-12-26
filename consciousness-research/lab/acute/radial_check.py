"""The analytic product and its stored low-precision value can have different directions."""
import torch
from timing import proposed,stable,mask_change

torch.manual_seed(370401)
g,u=[torch.randn(8,32,1024).bfloat16() for _ in range(2)]
actual=(g*u).float()
analytic=proposed(g.float(),u.float(),'damp')
for x in (analytic,-actual):
    d,_=stable(x,actual.norm(dim=-1,keepdim=True))
    for p in ('1','8'):
        lag=mask_change(d,19501,4,0,'lag_'+p,actual)
        rot=mask_change(d,19501,4,0,'circle_'+p,actual)
        residual=(lag-rot).norm(dim=-1)/lag.norm(dim=-1)
        yl=actual+.48*lag
        yr=actual+.48*rot
        relative=(yl.norm(dim=-1)/yr.norm(dim=-1)-1).abs()
        print('support 1/'+p, 'mean relative change',residual.mean().item(),
              'postnorm max difference',relative.max().item(),
              'post-cast changed entries',(yl.bfloat16()!=yr.bfloat16()).float().mean().item())
        assert relative.max()<1.e-5
        if x is analytic:assert residual.min()>0
        else:assert torch.equal(lag,rot)

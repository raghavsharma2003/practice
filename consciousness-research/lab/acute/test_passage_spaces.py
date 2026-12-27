"""Independent block projection checks, including deficient calibration rank."""
import torch
from passage_spaces import principal,normal,project

def test():
    for n in (0,1,12,60):
        x=normal(111,2,60,150,1)
        x[n:]=0
        q,r,e=principal(x,25,1,2)
        assert r==n
        for k in (1,4,16,25):
            y=project(x.view(1,6,10,150),q[None,:,:k]).view_as(x)
            torch.testing.assert_close((y*(x-y)).sum(1),torch.zeros(60,dtype=torch.float64))
            torch.testing.assert_close((x-y).square().sum(),torch.linalg.svdvals(x)[k:].square().sum())
        print('rank',r,'ok')

if __name__=='__main__':test()

"""The negative control from blind review must fail the corrected checks."""
import torch
import numpy as np
from review.lineage.kernel import Net,Tokenizer,V,CFG,CHECK
import lineage as worker

def test():
    torch.set_num_threads(1)
    x=[[1],[1],[0,3,0],[4,1]]
    t=Tokenizer('g')
    u=worker.uniforms('H',912301,64,2,2)[0]
    def run(leak,reverse,exchange):
        a,first=worker.sample((Net(leak),torch.eye(V)),t,CFG,x,u,
                                torch.tensor(CHECK),reverse,exchange)
        worker.validate(a,u,V)
        return a,first
    for leak in (False,True):
        a,first=run(leak,False,False)
        simple,_=run(leak,True,False)
        mixed,_=run(leak,True,True)
        assert np.array_equal(a,simple)
        assert np.array_equal(a,mixed)!=leak
        try:worker.verify_equal_parents(x,a,first)
        except AssertionError:assert leak
        else:assert not leak
    print('PASS ordinary repeat, positional fault revealed by both row exchange and equal-parent check')

if __name__=='__main__':test()

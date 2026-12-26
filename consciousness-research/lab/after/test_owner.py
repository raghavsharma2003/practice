from ownership import residual
from lessons import material,draw
from learn import tokenizer
import torch,sys

def test():
    torch.manual_seed(17)
    z=torch.randn(32,2,dtype=torch.float64,requires_grad=True)
    gap=z[:,0]-z[:,1]
    expected,=torch.autograd.grad(torch.nn.functional.cross_entropy(z,torch.zeros(32,dtype=torch.long)),z)
    values=residual(gap,'ordinary')
    got,=torch.autograd.grad(gap,z,grad_outputs=-values/32)
    torch.testing.assert_close(got,expected)
    for k,i in [('exchange',2),('order',1)]:
        e=residual(gap,k)
        assert torch.equal(e,values[torch.arange(32)^i]) and not e.requires_grad
    assert residual(gap,'constant').eq(.5).all()
    assert residual(gap,'pairmean').equal((values+values[torch.arange(32)^2])/2)
    for p in [torch.tensor([1.,2.]),torch.tensor([3.,-1.])]:
        x=torch.tensor([1.,2.])
        a,b=.8,.1
        first=a*x-b*p
        second=b*x-a*p
        torch.testing.assert_close((first-second)/2,(a-b)*(x+p)/2)
        torch.testing.assert_close((first+second)/2,(a+b)*(x-p)/2)
        if torch.equal(p,x):torch.testing.assert_close(first,-second)
    print('OK ordinary gradient and both permutations')
    for m in sys.argv[1:]:
        t=tokenizer(m)
        for lesson in draw():
            train,probe=material(t,lesson)
            assert all(lesson['new'] not in r['text'] for w in train for r in w)
            for w,packet in enumerate(train):
                assert sorted(r['ids'][r['role']^w] for r in packet)==sorted(r['ids'][r['role']^1^w] for r in packet)
                assert len(probe)==48
        print(m,'OK all lessons')
if __name__=='__main__':test()

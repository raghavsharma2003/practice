import torch
from transitions_plan import arms,rules
from timing import proposed,mask_change,stable

def check():
    torch.manual_seed(671)
    assert len(set(arms()))==16
    g,u=torch.randn(2,6,24,256)
    x=g*u
    for m in 'HR':
        assert len(list(rules(m)))==27
        for _,_,op,_ in rules(m):
            d=proposed(g,u,op)
            v,_=stable(d,x.norm(dim=2,keepdim=True))
            assert not v[:,0].any()
            assert torch.isfinite(v).all()
            assert torch.equal(d[:,:6],proposed(g[:,:6],u[:,:6],op))
            if '/' not in op:
                get=lambda tag:proposed(g,u,op+'/'+tag)
                assert torch.equal(get('entered')+get('left'),get('switched'))
                assert torch.equal(get('opposes')+get('supports'),d)
                assert ((get('stayed')!=0)&(get('switched')!=0)).sum()==0
                assert torch.equal(get('weaker')+get('stronger'),d)
    print('PASS temporal event support and prefix isolation')

if __name__=='__main__':check()

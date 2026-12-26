import torch,sys
from timing import proposed,previous,hook
from model import inputs,load,run
from items import develop

def unit():
    torch.manual_seed(527)
    g,u=torch.randn(2,8,17,100,dtype=torch.double)
    anti=proposed(g,u,'apart')
    assert torch.allclose(-anti,proposed(g,u,'relative1'))
    assert torch.equal(proposed(g,u,'branch'),proposed(g,u,'relative0'))
    assert torch.allclose(-anti+proposed(g,u,'branch'),2*proposed(g,u,'relative0.5'))
    assert torch.equal(anti,-proposed(u,g,'apart'))
    assert torch.allclose(anti,proposed(g,u,'gate')-proposed(g,u,'branch'))
    assert torch.allclose(anti[:,:9],proposed(g[:,:9],u[:,:9],'apart'))
    assert torch.count_nonzero(anti[:,0])==0
    assert (proposed(g,u,'apart_tangent')*g*u).sum(-1).abs().max()<1e-10
    h=1e-4
    def y(a):return (g+a*(previous(g)-g))*(u-a*(previous(u)-u))
    assert ((y(h)-y(-h))/(2*h)-anti).abs().max()<1e-9
    print('PASS reversal, causality, derivative and tangent',flush=True)

@torch.inference_mode()
def smoke(m):
    net=load(m,1,'cpu')
    _,b,_=inputs(m,list(develop(m))[:4],'cpu')
    c=run(net,m,b)
    pre=run(net,m,b)
    print('two clean', (c-pre).abs().max().item(),flush=True)
    hooks=lambda:sum(len(o._forward_hooks)+len(o._forward_pre_hooks) for o in net[0].modules())
    before=hooks()
    for control in [None,'noise','units']:
        with hook(net[0],('phase','early','apart',.10),control,547,verify=True):
            z=run(net,m,b)
            assert (z-c).abs().max()>.01
    after=run(net,m,b)
    print('hooks',before,hooks(),'after-clean',(after-c).abs().max().item(),flush=True)
    assert before==hooks()
    assert torch.equal(after,c)
    print(m,'PASS hook, branches, local norm, removal',flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    unit()
    for m in sys.argv[1:]:smoke(m)

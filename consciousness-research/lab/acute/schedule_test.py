"""A run must end after transmission, although past activations can still change logits."""
import sys,torch
from timing import hook,schedule
from model import load,inputs,run
from items import develop

def test():
    mask=torch.tensor([[1]*9+[0]*2,[1]*11])
    assert schedule('phase',mask) is None
    assert torch.equal(schedule('last',mask),mask.bool()&~schedule('past1',mask))
    for k in [1,4,8]:
        a=schedule('past'+str(k),mask)
        assert torch.equal(a.sum(1),mask.sum(1)-k)
        assert torch.equal(a,(torch.arange(11)<(mask.sum(1)[:,None]-k)))
        assert torch.equal(schedule('past'+str(k),mask,True),mask.bool())
    assert not schedule('last',mask,True).any()
    print('PASS unequal length clocks and truncated donors',flush=True)

@torch.inference_mode()
def check(m):
    model=load(m,1,'cpu')
    _,b,_=inputs(m,list(develop(m))[:4],'cpu')
    c=run(model,m,b)
    net=model[0]
    p=net.layers[0].mlp.down_proj
    for mode in ['last','past1','past4','past8']:
        active=schedule(mode,b['attention_mask'])
        rule=[mode,'early','branch',.15]
        for control in [None,'units','noise']:
            trace=[]
            def capture(module,args):
                trace.append(args[0].clone())
            h=p.register_forward_pre_hook(capture)
            try:
                with hook(net,rule,control,71,verify=True,active=active):
                    j=p.register_forward_pre_hook(capture)
                    try:z=run(model,m,b)
                    finally:j.remove()
            finally:h.remove()
            a,y=trace
            assert torch.equal(a[~active],y[~active])
            assert (a[active]!=y[active]).any()
            assert (z-c).abs().max()>.0001
            assert torch.equal(z,run(model,m,b,rule,control,71))
        print(m,mode,'PASS excluded rows unchanged, response transmitted',flush=True)
    assert torch.equal(c,run(model,m,b))

if __name__=='__main__':
    torch.set_num_threads(1)
    test()
    for m in sys.argv[1:]:check(m)

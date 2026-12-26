"""Independent small-matrix reference for the gradient and four simultaneous edits."""
import torch
from types import SimpleNamespace as NS
from plasticity import capture,factors,write,length

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj=torch.nn.Linear(6,6,bias=False)
        self.read=torch.nn.Linear(6,6,bias=False)
    def forward(self,input_ids,attention_mask,use_cache=False):
        z=self.proj(input_ids).tanh().cumsum(1)
        return NS(last_hidden_state=self.read(z))
class Batch(dict):
    __getattr__=dict.__getitem__

def test():
    torch.manual_seed(3)
    net,head=Toy(),torch.nn.Linear(6,5,bias=False)
    mods=[net.proj,net.read]
    for m in [net,head]:m.requires_grad_(False)
    b=Batch(input_ids=torch.randn(3,4,6),attention_mask=torch.tensor([[1,1,0,0],[1,1,1,0],[1,1,1,1]]))
    ids=torch.tensor([[2,1],[3,2],[0,4]])
    signs=torch.tensor([[1,1,1],[1,-1,1],[-1,1,-1],[-1,-1,-1]])
    gap,traces=capture((net,head),b,ids,mods)
    f=factors(traces,b.attention_mask,gap,signs,'full')
    scale=torch.tensor([.1,.2,.3,.4])
    x=torch.randn(2,4,6)
    with write(mods,f,scale):got=net(x.repeat(4,1,1),None).last_hidden_state
    dense=[]
    for j,y in enumerate(signs):
        net.requires_grad_(True)
        h=net(**b).last_hidden_state[torch.arange(3),[1,2,3]]
        logits=head(h).gather(1,ids)
        ll=torch.nn.functional.logsigmoid(y*(logits[:,0]-logits[:,1])).sum()
        grad=torch.autograd.grad(ll,list(net.parameters()))
        net.requires_grad_(False)
        for (u,v),dw in zip(f,grad,strict=True):
            torch.testing.assert_close(v[j].T@u,dw,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(length(f)[j],torch.cat([g.flatten() for g in grad]).norm())
        w1,w2=[m.weight+scale[j]*dw for m,dw in zip(mods,grad,strict=True)]
        dense.append((x@w1.T).tanh().cumsum(1)@w2.T)
    torch.testing.assert_close(torch.cat(dense),got,rtol=1e-5,atol=1e-6)
    assert all(not m._forward_hooks for m in mods)
    print('PASS all-token gradient, dense update, four-world separation, norm and cleanup')
if __name__=='__main__':test()

def score_test():
    import numpy as np
    from score_learning import score
    test=[dict(kind='transfer',block=i,role=r,order=o,ids=[5,8])
          for i in range(2) for r in range(3) for o in (0,1)]
    def run(fn):
        t=np.array([[fn(r['role'],x,y) for r in test] for x in (1,-1) for y in (1,-1)])
        d=dict(p=np.stack([(1+t)/2,(1-t)/2],-1),top=np.where(t>0,5,8))
        return score(test,d,d)
    perfect=run(lambda r,x,y:(x,y,0)[r])
    assert perfect['leak']==0 and perfect['joint']==perfect['own1']==perfect['own2']==1
    tilt=run(lambda r,x,y:x*.6+.1*(r-1))
    assert tilt['joint']==0 and np.isclose(tilt['leak'],.6) and tilt['own2']==0
    cancel=run(lambda r,x,y:(x,x*y,-x*y)[r])
    assert cancel['signed']==cancel['signednew']==0 and cancel['leak']==1
    collapse=run(lambda r,x,y:0.)
    assert collapse['joint']==collapse['own1']==collapse['own2']==collapse['leak']==0
    print('PASS oracle, common shift, signed cancellation, collapse')
if __name__=='__main__':score_test()

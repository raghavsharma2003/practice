"""One paired SGD update. Targets come exclusively from the shifted passage."""
import torch
from torch.nn.functional import cross_entropy
from learn import pulse,params,stream_seed,put,norm,logits

def language(pair,m,data,kind,sign,seed,backward=False):
    net,head=pair
    weights=params(net)
    total=0.
    for w in weights:
        assert w.grad is None
        w.requires_grad_(backward)
    try:
        with torch.set_grad_enabled(backward):
            for packet,b in enumerate(data.split(1)):
                with pulse(net,m,1+.25*sign,kind,stream_seed(seed,packet,kind)):
                    out=net(input_ids=b[:,:-1],use_cache=False).last_hidden_state
                    z=head(out)[0].float()
                    part=cross_entropy(z,b[0,1:])/len(data)
                    total+=part.detach().item()
                    if backward:part.backward()
                    del part,z,out
        if not backward:return total
        grad=[w.grad.detach() for w in weights]
    finally:
        for w in weights:
            w.requires_grad_(False)
            w.grad=None
    return grad,dict(loss=total,grad_norm=norm(grad))

@torch.no_grad()
def separate(pair,orig,grad,data,rate):
    p,q=distributions(pair,orig,grad,data,rate)
    return .5*((p.exp()-q.exp())*(p-q)).sum(-1).mean().item()

@torch.no_grad()
def distributions(pair,orig,grad,data,rate):
    out=[]
    for g in grad:
        put(pair[0],orig,g,rate)
        out.append(logits(pair,data).log_softmax(-1))
    return out

def match(pair,orig,grad,data,target=.005,tol=.00005,max_rate=.8192):
    # Per method, identical SGD rate on the two signs. No response probabilities as inputs.
    path=[]
    def measure(eta):
        val=separate(pair,orig,grad,data,eta)
        assert 0<=val<float('inf')
        path.append([eta,val])
        return val
    l,h=0.,.0002
    while measure(h)<target:
        l,h=h,h*2
        assert h<=max_rate
    for _ in range(32):
        mid=(l+h)/2
        d=measure(mid)
        if abs(d-target)<=tol:return path
        if d>target:h=mid
        else:l=mid
    raise ValueError('unmatched dose')

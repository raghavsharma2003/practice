"""CPU-only hook tests. No lookup of weights, prompts, labels or outputs."""
import torch
from torch import nn
from types import SimpleNamespace
from learn import pulse,stream_seed

def run():
    layers=[SimpleNamespace(post_attention_layernorm=nn.Linear(64,64,bias=False)) for _ in range(4)]
    model=SimpleNamespace(config=SimpleNamespace(hidden_size=64),layers=layers)
    y=torch.ones(2,9,64)
    with torch.no_grad():
        for l in layers:l.post_attention_layernorm.weight.copy_(torch.eye(64))
    def apply(kind,i):
        with pulse(model,'g',1.25,kind,stream_seed(17,i,kind)):
            return [l.post_attention_layernorm(y) for l in layers]
    for kind in ['noise','units','gain','detached']:
        v=apply(kind,0)
        w=apply(kind,1)
        repeat=apply(kind,0)
        for j,x in enumerate(v):
            assert x.equal(repeat[j]) and y.equal(layers[j].post_attention_layernorm(y))
            if j in (0,3):
                assert x.equal(y)
                continue
            assert torch.allclose((x-y).norm(dim=-1),y.norm(dim=-1)*.25)
            assert x.equal(w[j])==(kind!='noise')
            if kind=='units':
                assert (x!=y).sum(-1).eq(8).all() and x[0,0].expand_as(x).equal(x)
            if kind=='noise':
                assert len((x-y).flatten(0,1).unique(dim=0))==18 and not v[1].equal(v[2])
            if kind in ('gain','detached'):
                assert x.equal(1.25*y)
                grad,=torch.autograd.grad(x.sum(),layers[j].post_attention_layernorm.weight)
                assert grad.eq(18*(1.25 if kind=='gain' else 1.)).all()
    print('OK streams, layer range, norms, gradients, hook removal')
if __name__=='__main__':run()

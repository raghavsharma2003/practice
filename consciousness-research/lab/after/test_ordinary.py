"""Audit the sign pairing, teacher-free update, and dose against direct small examples."""
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn.functional import cross_entropy
from ordinary import language,match,put,params
from learn import pulse,logits

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn=nn.Module()
        self.self_attn.o_proj=nn.Linear(16,16,bias=False)
        self.mlp=nn.Module()
        self.mlp.down_proj=nn.Linear(16,16,bias=False)
    def forward(self,x):
        y=x+self.self_attn.o_proj(x)
        return y+self.mlp.down_proj(torch.tanh(y))

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList(Block() for _ in range(4))
        self.embed=nn.Embedding(9,16)
        self.config=SimpleNamespace(hidden_size=16)
    def forward(self,input_ids,use_cache):
        assert not use_cache
        x=self.embed(input_ids)
        for layer in self.layers:x=layer(x)
        return SimpleNamespace(last_hidden_state=x)

def run():
    torch.manual_seed(761)
    net=Model().requires_grad_(False)
    head=nn.Linear(16,9,bias=False).requires_grad_(False)
    pair=net,head
    data=torch.randint(9,size=(8,96))
    cal=torch.randint(9,size=(4,96))
    weights=params(net)
    orig=[w.detach().clone() for w in weights]
    for kind in ('gain','noise','units'):
        gradients=[]
        for i in (1,-1):
            g,info=language(pair,'q',data,kind,i,17,True)
            assert all(w.equal(o) and w.grad is None for w,o in zip(weights,orig))
            if kind=='gain':
                for w in weights:w.requires_grad_(True)
                with pulse(net,'q',1+.25*i):
                    z=head(net(data,False).last_hidden_state[:,:-1])
                    loss=cross_entropy(z.transpose(1,2),data[:,1:])
                assert abs(loss.item()-info['loss'])<1e-5
                for a,b in zip(g,torch.autograd.grad(loss,weights),strict=True):
                    torch.testing.assert_close(a,b)
                for w in weights:w.requires_grad_(False)
            gradients.append(g)
        rate,d=match(pair,orig,gradients,cal,max_rate=30.)[-1]
        vectors=[]
        for g in gradients:
            put(net,orig,g,rate)
            for a,b,c in zip(weights,orig,g):torch.testing.assert_close(a,b-rate*c)
            vectors.append(logits(pair,cal).double().softmax(-1))
        p,q=vectors
        actual=((p*(p/q).log()).sum(-1).mean()+(q*(q/p).log()).sum(-1).mean())/2
        assert abs(actual.item()-d)<1e-6 and abs(d-.005)<.00005
        put(net,orig,g,0.)
        print(kind,'OK')
if __name__=='__main__':run()

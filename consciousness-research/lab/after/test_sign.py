"""Dose math and paired-direction tests with no model outputs."""
import torch
from types import SimpleNamespace
from sign_run import draws,search,distance,intervention
from test_ordinary import Model

def run():
    net=Model().requires_grad_(False)
    net.config=SimpleNamespace(hidden_size=16)
    b=SimpleNamespace(input_ids=torch.ones(6,4,dtype=torch.long))
    y=torch.randn(6,4,16)
    site=net.layers[1].self_attn.o_proj
    x=site(y)
    for kind in ('noise','units'):
        f=draws(net,'Q',b,kind,101,0)
        assert f[0].equal(draws(net,'Q',b,kind,101,1)[0])==(kind=='units')
        assert not f[0].equal(draws(net,'Q',b,kind,2027,0)[0])
        if kind=='noise':assert f[0][::2].equal(f[0][1::2]) and not f[0][0].equal(f[0][2])
        h=torch.arange(6)[:,None,None]*.05
        with intervention(net,'Q',kind,h,f):delta=site(y)-x
        torch.testing.assert_close(delta.norm(dim=-1),x.norm(dim=-1)*h.squeeze(-1))
        with intervention(net,'Q',kind,-h,f):torch.testing.assert_close(site(y)-x,-delta)
        assert site(y).equal(x)
    r=torch.tensor([0.,.05,.125,.25,.26,.4999,.76,3.,15.,40.])
    result,n=search(lambda a:a.square(),r.square())
    assert ((result[:-1].square()-r[:-1].square()).abs()<=.0001+.005*r[:-1].square()).all()
    assert result[-1]==16 and n[-1]==0
    z=torch.randn(7,4000,dtype=torch.float64)
    q=torch.randn_like(z)
    d=distance(z.log_softmax(-1),q)
    torch.testing.assert_close(d,torch.distributions.kl_divergence(
        torch.distributions.Categorical(logits=z),torch.distributions.Categorical(logits=q)))
    print('OK paired controls, per-row norm, bisection, impossible-match flag and KL orientation')
if __name__=='__main__':run()

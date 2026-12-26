"""Per-example dose, without base involvement. Scores see only saved logits."""
import torch

def scale(clean,z,dose):
    # Compute final residual mixing coefficient, exploiting the linear biasless head.
    p=clean.double().log_softmax(1)
    delta=z.double()-clean.double()
    delta=delta-(delta*p.exp()).sum(1,keepdim=True)
    def gap(x):return (p+x[:,None]*delta).logsumexp(1)
    hi=torch.ones_like(p[:,0])
    lo=hi*0
    for i in range(16):
        miss=gap(hi)<dose
        if not miss.any():break
        hi[miss]*=2
    assert (gap(hi)>=dose).all()
    for i in range(29):
        mid=(lo+hi)/2
        low=gap(mid)<dose
        lo=torch.where(low,mid,lo)
        hi=torch.where(low,hi,mid)
    a=(hi+lo)/2
    assert (a>0).all() and (gap(a)-dose).abs().max()<1e-6
    return clean.double()+a[:,None]*(z.double()-clean.double()),a

def winners(x):
    top,ids=x.topk(33,dim=-1)
    ties=(top[:,1:]==top[:,:-1]).any(1)
    if ties.any():ids[ties]=torch.argsort(x[ties],dim=-1,descending=True,stable=True)[:,:33]
    return ids[:,:32],ties

def capture(x,b):
    ids,tie=winners(x)
    return (b.gather(1,ids)*(.75**torch.arange(32,device=b.device,dtype=torch.double))).sum(1),ids[:,0],tie

class Gauge:
    def __init__(self,base,clean):
        self.clean=clean
        self.b=base.double().softmax(1)
        self.lp=clean.double().log_softmax(1)
        self.p=self.lp.exp()
        self.bound,self.base_token,_=capture(base,self.b)
        self.start,self.token,_=capture(clean,self.b)
        self.bc=(self.b*self.p).sqrt().sum(1)
    def stats(self,x):
        lq=x.double().log_softmax(1)
        score,w,tie=capture(x,self.b)
        return dict(gain=score-self.start,h2=(self.b*lq.exp()).sqrt().sum(1)-self.bc,
                    kl=((self.lp-lq)*self.p).sum(1),changed=w!=self.token,
                    correct=w==self.base_token,winner=w,tie=tie)

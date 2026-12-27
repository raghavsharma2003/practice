"""Paired hidden states. All suffix tokens arrive after the two prefill decisions."""
import torch
import numpy as np
from copy import deepcopy
from timing import hook
from frozen import direction,tensors
from unsaid_train import bits

def compare(a,b):
    for left,right in zip(a.layers,b.layers,strict=True):
        for x,y in zip(tensors(vars(left)),tensors(vars(right)),strict=True):
            assert x.shape==y.shape and x.dtype==y.dtype
            if x.numel():assert x.data_ptr()!=y.data_ptr()
            yield (x!=y).any()

class Interrupted:
    def __init__(self,model,inputs,t,width,arm,seeds):
        net,w=model
        self.net,self.w=net,w
        dev=w.device
        lengths=torch.tensor([len(i) for i in inputs],device=dev)
        clock=torch.arange(width,device=dev)[None,:]+lengths[:,None]-width
        x=torch.tensor([[t.pad_token_id]*(width-len(i))+i for i in inputs],device=dev)
        self.mask=(clock>=0).long()
        assert x.shape==(len(inputs),width) and torch.equal(x[::2],x[1::2])
        assert torch.equal(lengths[::2],lengths[1::2])
        self.batch=dict(input_ids=x,attention_mask=self.mask,position_ids=clock.clamp_min(0),use_cache=True)
        active=(clock>0)&(clock<lengths[:,None]-arm['withdraw'])
        assert not active[:,-4:].any()
        self.options=dict(rule=arm['rule'],control=direction(arm),seed=tuple(seeds),active=active,clock=clock)
        self.trajectory=[]
        self.status=[]

    def prefill(self,cut):
        handles=[]
        try:
            assert len(self.trajectory)==(len(self.net.layers) if cut else 0)
            for j,block in enumerate(self.net.layers):
                def hook_state(mod,args,y,idx=j):
                    if cut:return torch.cat([y[:,:-1],self.trajectory[idx]],1)
                    assert idx==len(self.trajectory)
                    self.trajectory.append(y[:,-1:].clone())
                handles.append(block.register_forward_hook(hook_state))
            with hook(self.net,**(dict(rule=None) if cut else self.options)):
                out=self.net(**self.batch)
            z=out.last_hidden_state[:,-1].contiguous().float()@self.w.T
            self.cache=out.cache
            v=bits(self.cache)
            if cut:
                assert torch.equal(z,self.z) and np.array_equal(v,self.v)
            else:
                self.v=v
                self.z=z
            self.status.append(torch.isfinite(z).logical_not().any())
        finally:
            for handle in handles:handle.remove()

    def append(self,ids):
        cache=deepcopy(self.cache)
        self.status.append(torch.stack(list(compare(self.cache,cache))).any())
        prompt=torch.tensor(ids,dtype=torch.long,device=self.w.device)
        assert torch.equal(prompt[::2],prompt[1::2])
        mask=torch.cat((self.mask,torch.ones_like(prompt)),1)
        pos=(mask.cumsum(1)-1)[:,-prompt.size(1):]
        q=self.net(input_ids=prompt,attention_mask=mask,position_ids=pos,cache=cache,use_cache=True)
        assert q.cache is cache
        return q.last_hidden_state[:,-1].contiguous().float()@self.w.T

    def verify(self):
        assert len(self.status)>1 and not torch.stack(self.status).any()
        self.status=[]
        del self.cache

def distances(z):
    # Compute Hellinger squared directly for accuracy very near zero.
    p=z.double().softmax(1)
    a,b=p[::2],p[1::2]
    tv=.5*(a-b).abs().sum(1)
    h2=.5*(a.sqrt()-b.sqrt()).square().sum(1)
    return torch.stack([tv,h2],1)

def respond(c,query,sham=False):
    ids=[q[0] for q in query for _ in range(2)]
    z=c.append(ids)
    if sham:
        i=torch.arange(len(z),device=z.device)
        own=c.z.argmax(1)
        other=own[i^1]
        save=c.z
        c.z=save.clone()
        c.z[i,other]=save.amax(1)+1
        assert torch.equal(c.z.argmax(1),other)
        assert torch.equal(z,c.append(ids))
        assert np.array_equal(bits(c.cache),c.v)
        c.z=save
    options=torch.tensor([q[1:3] for q in query for _ in range(2)],device=z.device)
    largest,k=z.max(1,keepdim=True)
    obs=torch.cat((k.double(),largest.double(),z.gather(1,options).double(),z.double().logsumexp(1,keepdim=True)),1)
    return torch.cat([distances(z),obs.reshape(-1,10)],1)

"""Exact replay of the effect of an earlier prefix at the untouched suffix of a causal model."""
import torch
from timing import hook
from frozen import direction

class Receiver:
    """All public tensors use original row order, including after batch shuffling."""
    def __init__(self,model,t,rule,ids,width,batch,reverse):
        self.net,self.w=model
        self.device=self.w.device
        self.rule=rule
        self.r=rule['withdraw']
        self.n=len(ids)
        assert self.n<=batch and self.n>=1
        self.depth=len(self.net.layers)
        self.d=self.w.size(1)
        self.shape=(self.depth,self.n,self.r,self.d)
        order=torch.arange(batch,device=self.device)
        if reverse:order=(batch-1-order).roll(3)
        self.remove=order.argsort()[:self.n]
        self.add=order%self.n
        if reverse and self.n>1:
            assert not torch.equal(self.remove,torch.arange(self.n,device=self.device))
        lengths=torch.tensor(list(map(len,ids)),device=self.device)
        assert lengths.max()<=width and lengths.min()>self.r
        clock=lengths[:,None]-width+torch.arange(width,device=self.device)
        valid=clock>=0
        x=torch.tensor([[t.pad_token_id]*(width-len(row))+row for row in ids],device=self.device)
        self.batch=dict(input_ids=x[self.add],attention_mask=valid[self.add].long(),
                        position_ids=clock[self.add].clamp_min(0),use_cache=True)
        active=(clock>0)&(clock<lengths[:,None]-self.r)
        assert not active[:,-self.r:].any()
        self.kwargs=dict(rule=rule['rule'],control=direction(rule),active=active[self.add],
                         seed=rule['seed'],clock=clock[self.add])
        self.paths=[]
        for pulse in [False,True]:
            cache=[]
            def save(i,y):
                assert i==len(cache)
                cache.append(y.clone())
            z=self.run(pulse,save)
            tail=torch.stack([x[self.remove,-self.r:] for x in cache])
            self.paths.append((cache,tail,z))
        assert self.paths[0][1].shape==self.shape

    def run(self,pulse,callback):
        handles=[]
        try:
            for i,block in enumerate(self.net.layers):
                def visit(module,args,y,k=i):return callback(k,y)
                handles.append(block.register_forward_hook(visit))
            with hook(self.net,**(self.kwargs if pulse else dict(rule=None))):
                h=self.net(**self.batch).last_hidden_state[:,-1].contiguous()
            z=h.float()@self.w.T
            return z[self.remove]
        finally:
            for h in handles:h.remove()

    def checked(self,base,fn):
        states=self.paths[base][0]
        tests=[]
        def process(k,y):
            assert k==len(tests)
            tail=y[:,-self.r:]
            ok=(y[:,:-self.r]==states[k][:,:-self.r]).all()
            a=tail[self.remove]
            ok=ok&(tail==a[self.add]).all()
            tests.append(ok)
            b=fn(k,a)
            assert a.shape==b.shape and a.dtype==b.dtype
            return torch.cat((y[:,:-self.r],b[self.add]),1)
        final=self.run(base,process)
        assert len(tests)==self.depth and torch.stack(tests).all() and torch.isfinite(final).all()
        return final

    def record(self,base):
        # Use base sender, donor receiver. Force only AFTER measuring the
        # block output on the incoming donor suffix. No future access.
        donor=self.paths[1-base][1]
        raw=[]
        def clamp(k,x):
            raw.append(x)
            return donor[k]
        z=self.checked(base,clamp)
        assert torch.equal(z,self.paths[1-base][2])
        raw=torch.stack(raw)
        return donor.double()-raw.double(),raw

    def replay(self,base,edit,*,expect=None):
        assert edit.shape==self.shape and edit.dtype in (torch.float32,torch.float64)
        record=[]
        tests=[]
        def add(k,a):
            post=(a.double()+edit[k].double()).to(a.dtype)
            if expect is not None:
                tests.append((self.paths[expect][1][k]==post).all())
            record.append(post.double()-a.double())
            return post
        z=self.checked(base,add)
        if expect is not None:
            assert torch.stack(tests).all() and torch.equal(z,self.paths[expect][2])
        return z,torch.stack(record)

    def endpoint(self,base):
        d,raw=self.record(base)
        z0,zero=self.replay(base,torch.zeros_like(d),expect=base)
        z1,real=self.replay(base,d,expect=1-base)
        assert (zero==0).all() and torch.equal(real,d)
        return d,raw,z0,z1

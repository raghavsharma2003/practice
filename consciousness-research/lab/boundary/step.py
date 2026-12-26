"""Cache only unperturbed past. Intervene for one step with a summary of past MLP writes."""
import copy
import torch
from torch.nn.functional import normalize
import numpy as np

class Pulse:
    def __init__(self,model,b,band=(1/3,5/6)):
        net,self.head=model
        self.net=net
        ids,mask=b['input_ids'],b['attention_mask']
        # Right to left padding without changing real tokens.
        pos=torch.arange(ids.size(1))[None,:]+mask.sum(1,keepdim=True)
        ids=ids.gather(1,pos%mask.size(1))
        mask=mask.gather(1,pos%mask.size(1))
        self.ids=ids[:,-1:]
        self.mask=mask
        self.positions=(mask.cumsum(1)-1).clamp_min(0)
        L=len(net.layers)
        self.mods=[layer.mlp.down_proj for layer in net.layers[int(L*band[0]):int(L*band[1])]]
        self.history={}
        def observe(mod,args):
            x=args[0]
            self.history[mod]=(normalize(x,dim=-1)*mask[:,:-1,None]).sum(1,keepdim=True)
        handles=[mod.register_forward_pre_hook(observe) for mod in self.mods]
        try:
            out=net(input_ids=ids[:,:-1],attention_mask=mask[:,:-1],
                    position_ids=self.positions[:,:-1],use_cache=True)
            self.cache=out.cache
        finally:
            for h in handles:h.remove()
        assert len(self.history)==len(self.mods)
    def run(self,op='clean',gain=0.,seed=17):
        rng=torch.Generator().manual_seed(seed)
        def intervene(mod,args):
            x=args[0]
            mag=x.norm(dim=-1,keepdim=True)
            v=normalize(x,dim=-1)
            u=normalize(self.history[mod]+v,dim=-1)
            if op=='pulse':delta=u-v
            elif op=='tangent':delta=u-(u*v).sum(-1,True)*v
            elif op=='radial':delta=((u*v).sum(-1,True)-1)*v
            elif op=='uniform':delta=-v
            elif op=='mask':
                channels=torch.randperm(x.shape[-1],generator=rng)[:x.shape[-1]//8]
                delta=torch.zeros_like(x)
                delta[:,:,channels]=(u-v)[:,:,channels]
            elif op=='noise':
                # Independent noise across channels, shared between matched speaker rows.
                assert x.size(0)%2==0
                w=torch.randn((x.size(0)//2,1,x.size(-1)),generator=rng)
                delta=w.repeat_interleave(2,0)/np.sqrt(x.size(-1))
            elif op in ('units','gauss','permute'):
                if op=='units':
                    channels=torch.randperm(x.shape[-1],generator=rng)[:x.shape[-1]//8]
                    d=torch.zeros_like(x)
                    d[:,:,channels]=(u-v)[:,:,channels]
                    delta=normalize(d,dim=-1)*(u-v).norm(dim=-1,keepdim=True)
                elif op=='gauss':
                    assert x.size(0)%2==0
                    w=torch.randn((x.size(0)//2,1,x.size(-1)),generator=rng)
                    delta=w.repeat_interleave(2,0)*(u-v).norm(dim=-1,keepdim=True)/np.sqrt(x.size(-1))
                else:
                    delta=(u-v)[:,:,torch.randperm(x.shape[-1],generator=rng)]
            elif op=='neutral':
                delta=normalize(self.neutral[mod]+v,dim=-1)-v
            elif op=='joint':
                delta=normalize(self.history[mod].mean(0,True)+v,dim=-1)-v
            elif op=='mate':delta=u[torch.arange(len(u))^1]-v
            elif op=='foreign':delta=u.roll(2,0)-v
            else:raise ValueError(op)
            return (x+gain*mag*delta,)
        handles=[] if op=='clean' else [mod.register_forward_pre_hook(intervene) for mod in self.mods]
        try:
            out=self.net(input_ids=self.ids,attention_mask=self.mask,position_ids=self.positions[:,-1:],
                         cache=copy.deepcopy(self.cache),use_cache=True)
            return self.head(out.last_hidden_state[:,0]).numpy()
        finally:
            for h in handles:h.remove()

if __name__=='__main__':
    from engine import batch,network,forward,metrics
    from discover import task
    import time,sys
    with torch.inference_mode():
        m=sys.argv[1]
        t,b=batch(m,task())
        base=forward(network(m,False),b)
        model=network(m,True)
        start=time.monotonic()
        p=Pulse(model,b)
        c=p.run()
        z=p.run('pulse',.18)
        print('cached',time.monotonic()-start,flush=True)
        last=torch.arange(b['input_ids'].size(1))[None,:]==b['attention_mask'].sum(1,True)-1
        for a,l in [(c,0.),(z,.18)]:
            full=forward(model,b,'phasic',l,(1/3,5/6),17,last)
            print('check',l,'max error',abs(a-full).max(),'argmax changes',sum(a.argmax(1)!=full.argmax(1)),flush=True)
        for op,a in [('pulse',.18),('tangent',.18),('radial',.18),('pulse',.27),
                     ('mate',.18),('foreign',.18),('noise',.24),('mask',.6)]:
            st=time.monotonic()
            r=metrics(c,base,p.run(op,a)).reshape(-1,2,6)
            print(op,a,'mean',r.mean(0).round(5).tolist(),'diff',np.round((r[:,0,2]-r[:,1,2]).mean(),6),
                  'seconds',round(time.monotonic()-st,2),flush=True)

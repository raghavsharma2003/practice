"""Exact replay from the last unmodified block of an immutable, fixed input batch."""
from types import SimpleNamespace
import torch

class Prefix:
    # Only for inference. The learner never receives these tensors.
    def __init__(self,net,start):
        self.net=net
        self.start=start
        self.stored={}
        self.hits=0

    @torch.no_grad()
    def __call__(self,input_ids,attention_mask=None,use_cache=False):
        assert use_cache is False
        key=(tuple(input_ids.shape),attention_mask is None)
        variants=self.stored.setdefault(key,[])
        for ids,mask,h,rest in variants:
            if torch.equal(input_ids,ids) and (mask is None or torch.equal(mask,attention_mask)):
                self.hits+=1
                return self.forward(h,rest)
        layers=self.net.layers
        # Prepare before the first write, using only the unmodified network.
        assert not any(m._forward_hooks for l in layers for m in l.modules())
        rest=[]
        hidden=[]
        def copy(mod,args,kwargs):
            assert len(args)==1 and kwargs.get('cache') is None
            if not rest:hidden.append(args[0].detach().clone())
            rest.append((mod,kwargs))
        handles=[]
        try:
            for l in layers[self.start:]:
                handles.append(l.register_forward_pre_hook(copy,with_kwargs=True))
            original=self.net(input_ids=input_ids,attention_mask=attention_mask,use_cache=False)
        finally:
            for h in handles:h.remove()
        assert len(rest)==len(layers)-self.start
        fresh=self.forward(hidden[0],rest)
        assert torch.equal(original.last_hidden_state,fresh.last_hidden_state)
        variants.append((input_ids.clone(),None if attention_mask is None else attention_mask.clone(),hidden[0],rest))
        return original

    def forward(self,h,rest):
        z=h.clone()
        for layer,kw in rest:z=layer(z,**kw)
        return SimpleNamespace(last_hidden_state=self.net.norm(z))

def cached(pair,band):
    net,head=pair
    start={'late':3*len(net.layers)//4,'middle':len(net.layers)//2,
           'early':len(net.layers)//4}[band]
    return Prefix(net,start),head

def compare(m,device):
    from learning import load_model,evaluate,ids,world_targets
    from learn import tokenizer
    from record import rows,sample
    from sign_run import pack
    from plasticity import sites,write,capture,factors,length
    pair=load_model(m,device)
    t=tokenizer(m)
    lesson=sample(37,0,n=2)
    train=rows(t,lesson,['learn'])
    batch=pack(t,train,device)
    token=ids(train,device)
    test=rows(t,lesson,['transfer'])[:6]
    trial=pack(t,test,device),ids(test,device)
    for band in ['late','middle']:
        cached_pair=cached(pair,band)
        base=evaluate(pair,*trial)
        assert evaluate(cached_pair,*trial)==base
        mods=sites(pair[0],band,'mlp')
        gap,trace=capture(pair,batch,token,mods)
        fs=factors(trace,batch.attention_mask,gap,world_targets(train,device),'ordinary')
        a=.1/length(fs)
        with write(mods,fs,a):
            edited=evaluate(pair,*trial)
            assert edited==evaluate(cached_pair,*trial)
        assert edited!=base
        assert evaluate(cached_pair,*trial)==base
        print(m,band,'PASS clean / edited / rollback, including all vocabulary winners')

if __name__=='__main__':
    import sys
    compare(*sys.argv[1:])

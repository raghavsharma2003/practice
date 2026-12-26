"""Fork each suffix from a single edited cache. No edit may see a suffix or answer."""
import sys, json, time
from pathlib import Path
import numpy as np
import torch
from loop import cloneit,read,network,batch,tokenizer
from worlds import episodes,episode,instructions

seeds=(17,101,1009)
def edit(prefix,kind,seed,off):
    # prefix has both orders of each episode, first order is the recipient.

    for index,layer in enumerate(prefix.layers):
        if not hasattr(layer,'keys'):continue
        x=layer.keys
        old,new=x[::2],x[1::2]
        delta=new-old
        _,h,t,d=delta.shape
        if kind=='keys':old.copy_(new)
        elif kind=='values':layer.values[::2].copy_(layer.values[1::2])
        elif kind=='joint':
            old.copy_(new)
            layer.values[::2].copy_(layer.values[1::2])
        elif kind in ('gauss','units'):
            if kind=='units':
                rng=torch.Generator().manual_seed(1000*seed+index)
                mask=torch.zeros((h,d))
                for i in range(h):mask[i,torch.randperm(d,generator=rng)[:d//8]]=1.
                raw=delta*mask[None,:,None,:]
            else:
                raw=torch.stack([torch.randn((h,t,d),generator=torch.Generator().manual_seed(
                    100000*seed+100*(off+j)+index)) for j in range(len(old))])
            norm=delta.norm(dim=-1,keepdim=True)
            assert not ((raw.norm(dim=-1,keepdim=True)==0)&(norm>0)).any()
            step=torch.nn.functional.normalize(raw,dim=-1,eps=1e-30)*norm
            torch.testing.assert_close(step.norm(dim=-1,keepdim=True),norm,atol=1e-6,rtol=1e-5)
            before=old.clone()
            old.add_(step)
            torch.testing.assert_close((old-before).norm(dim=-1,keepdim=True),norm,
                                       atol=2e-5,rtol=1e-5)
        else:raise ValueError(kind)

@torch.inference_mode()
def collect(m,folder):
    import copy
    dest=Path(folder)/m
    dest.mkdir(exist_ok=False,parents=True)
    st=time.monotonic()
    t=tokenizer(m)
    data=[episode(t,m,e,instructions[m]) for e in episodes]
    ps=[p for orders,_,_ in data for p in orders]
    _,b=batch(m,ps)
    assert b['attention_mask'].all()
    k=b['input_ids'].size(1)
    both=[p+q for orders,queries,_ in data for p in orders for q in queries]
    _,f=batch(m,both)
    assert (b['input_ids'].repeat_interleave(10,0)==f['input_ids'][:,:k]).all()
    assert (f['input_ids'].reshape(len(data),2,10,-1)[:,0,:,k:]==f['input_ids'].reshape(len(data),2,10,-1)[:,1,:,k:]).all()
    pair=network(m,True)
    assert getattr(pair[0].config,'final_logit_softcapping',None) is None
    assert not getattr(pair[0].config,'use_bidirectional_attention',False)
    def report(*msg):print(m,*msg,round(time.monotonic()-st,1),flush=True)
    np.save(dest/'answers',np.stack([v[2] for v in data]))
    report('ready')
    for off in range(0,len(data),4):
        a={k:v[2*off:2*(off+4)] for k,v in b.items()}
        cache=pair[0](**a,use_cache=True).cache
        report(off,'prefix')
        arms=[('clean',0),('donor',0),('keys',0),('values',0),('joint',0)]
        arms.extend((name,seed) for name in ['gauss','units'] for seed in seeds)
        for kind,seed in arms:
            treated=copy.deepcopy(cache)
            if kind not in ('clean','donor'):edit(treated,kind,seed,off)
            # Rows in natural order, never mask one option or supply a desired token.
            nq=6 if seed else 10
            idx=(2*torch.arange(4)+int(kind=='donor')).repeat_interleave(nq)
            rows=(2*off+idx)*10+torch.arange(nq).repeat(4)
            full={k:v[rows] for k,v in f.items()}
            tmp=cloneit(treated,idx)
            assert (full['attention_mask'].sum(1)>k).all() and full['attention_mask'][:,:k].all()
            assert all(layer.keys.shape[2]==k for layer in tmp.layers if hasattr(layer,'keys'))
            z=read(pair,full,tmp,k)
            assert np.isfinite(z).all()
            key=kind+str(seed) if seed else kind
            np.save(dest/f'{key}-{off}',z.reshape(4,nq,-1))
            del tmp,treated,z
            report(off,key)
        del cache

if __name__=='__main__':collect(*sys.argv[1:])

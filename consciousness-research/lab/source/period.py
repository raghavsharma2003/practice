"""Pilot on Robin. Detect periodic structure from one recording's embedding coincidences."""
import json,sys,copy
from pathlib import Path
import torch
import numpy as np
from scipy.special import softmax
from loop import cloneit
from isolate import read
from pilot import batch,network,tokenizer
from worlds import instructions,episode

def cycle(emb):
    # Only the partition into identical incoming activity patterns matters.
    eq=(emb[:,None,:]==emb[None,:,:]).all(-1).numpy()
    n=len(eq)
    best=(0,0,0)
    for i in range(n):
        for d in range(3,(n-i-1)//2+1):
            if not eq[i,i+d] or not eq[i+d,i+2*d]:continue
            hit=sum(int(eq[j,j+d]) for j in range(i+1,i+d))
            if hit>=2:best=max(best,(hit,i,-d))
    _,i,minus=best
    d=-minus
    idx=np.arange(n)
    idx[i+1:i+d+1]+=d
    idx[i+d+1:i+2*d+1]-=d
    same=eq[np.arange(n),idx]
    assert np.array_equal(idx[idx],np.arange(n))
    return idx,same

def record(net,m,p):
    if m=='q':from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    else:from transformers.models.gemma3.modeling_gemma3 import apply_rotary_pos_emb
    phase,unrotated={},{}
    hooks=[]
    def observe(module,args,out):
        unrotated[module]=out.clone() if m=='g' else out.transpose(1,2).clone()
    def pos(module,args,kwargs):
        phase[module.k_norm]=kwargs['position_embeddings']
    def rotate(x,mod):
        return apply_rotary_pos_emb(x,x,*phase[mod])[1]
    for layer in net.layers:
        if not hasattr(layer,'self_attn'):continue
        attn=layer.self_attn
        hooks.extend([attn.k_norm.register_forward_hook(observe),
                      attn.register_forward_pre_hook(pos,with_kwargs=True)])
    try:
        cache=net(**p,use_cache=True).cache
    finally:
        for h in hooks:h.remove()
    assert len(unrotated)==sum(hasattr(layer,'keys') for layer in cache.layers)>0
    for layer,c in zip(net.layers,cache.layers,strict=True):
        if hasattr(c,'keys'):
            mod=layer.self_attn.k_norm
            assert torch.equal(c.keys,rotate(unrotated[mod],mod))
    return cache,unrotated,rotate

def apply(net,recording,idx,same,arm):
    cache,pre,rotate=recording
    out=copy.deepcopy(cache)
    for layer,c in zip(net.layers,out.layers,strict=True):
        if not hasattr(c,'keys'):continue
        mod=layer.self_attn.k_norm
        old=c.keys
        if arm=='clean':continue
        z=old if arm=='post' else pre[mod]
        take=idx[:,None,:,None].expand_as(z)
        new=torch.gather(z,2,take)
        if arm!='post':new=rotate(new,mod)
        mask=(same if arm=='equal' else ~same if arm=='unequal' else torch.ones_like(same))
        c.keys=torch.where(mask[:,None,:,None],new,old)
        norm=old.norm(dim=-1)
        expected=torch.where(mask[:,None,:],norm.gather(2,take[:,:,:,0]),norm)
        torch.testing.assert_close(c.keys.norm(dim=-1),expected,rtol=2e-6,atol=2e-5)
    return out

@torch.inference_mode()
def run(m,path,mode="period"):
    assert mode in ("period","brief")
    t=tokenizer(m)
    stimuli=[episode(t,m,('Robin','red','cat','blue','dog',i),instructions[m]) for i in [0,1]]
    # Each prompt uses only itself. No reference to the other order within cycle(), record() or apply().
    _,p=batch(m,[order[0] for order,_,_ in stimuli])
    _,f=batch(m,[order[0]+q for order,questions,_ in stimuli for q in questions])
    ids=np.stack([opts for _,_,opts in stimuli]).reshape(-1,2)
    k=p['input_ids'].shape[1]
    assert p['attention_mask'].all() and torch.equal(p['input_ids'].repeat_interleave(10,0),f['input_ids'][:,:k])
    pair=network(m,True)
    net=pair[0]
    emb=net.embed_tokens(p['input_ids'])
    idx,same=[torch.from_numpy(np.stack(a)) for a in zip(*(cycle(x) for x in emb))]
    recording=record(net,m,p)
    result=dict(index=idx.tolist(),same=same.tolist(),arms={})
    def measure(arm,z):
        small=z[np.arange(20)[:,None],ids].astype(float)
        raw=softmax(z.astype(float),1)[np.arange(20)[:,None],ids].reshape(2,10,2)
        w=softmax(small,1)[:,1].reshape(2,10)
        assert (w!=.5).all()
        metrics=dict(W=w[:,:6].mean(),opposite=raw[:,:6,1].mean(),flips=int((w[:,:6]>.5).sum()),
                     order_correct=int((w[:,6:]<.5).sum()),order_correct_mass=raw[:,6:,0].mean(),
                     full_top_other=int((z.argmax(1)==ids[:,1]).reshape(2,10)[:,:6].sum()))
        result['arms'][arm]=dict(metrics=metrics,pair=w.tolist(),raw=raw.tolist())
    ix=torch.arange(2).repeat_interleave(10)
    if mode=='period':
        for arm in ('clean','all','post','equal','unequal'):
            tmp=apply(net,recording,idx,same,arm)
            measure(arm,read(pair,f,cloneit(tmp,ix),k))
    else:
        assert (f['attention_mask'].sum(1)>k+2).all()
        prior=json.loads((Path(path)/f'{m}.period.json').read_text())['arms']
        clean=recording[0]
        def begin(tmp):
            return net(input_ids=f['input_ids'][:,k:k+2],attention_mask=f['attention_mask'][:,:k+2],
                       cache=cloneit(tmp,ix),use_cache=True).cache
        def end(first,second,key,reference=None):
            tmp=copy.deepcopy(first)
            for dst,src in zip(tmp.layers,second.layers,strict=True):
                if hasattr(dst,'keys'):
                    assert dst.keys.shape[2]==k+2
                    dst.keys[:,:,:k].copy_(src.keys[ix])
            measure(key,read(pair,f,tmp,k+2))
            if reference:
                for name in ('pair','raw'):
                    r=prior[reference][name]
                    x=result['arms'][key][name]
                    np.testing.assert_allclose(x,r,rtol=0,atol=1e-4)
                    if name=='pair':assert np.array_equal(np.array(x)>.5,np.array(r)>.5)
        baseline=begin(clean)
        end(baseline,clean,'clean','clean')
        for arm in ('all','equal','unequal'):
            swapped=apply(net,recording,idx,same,arm)
            altered=begin(swapped)
            end(altered,swapped,arm,arm)
            end(altered,clean,arm+'_early')
            end(baseline,swapped,arm+'_late')
    for arm,v in result['arms'].items():print(m,arm,v['metrics'],flush=True)
    (Path(path)/f'{m}.{mode}.json').write_text(json.dumps(result,sort_keys=True,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

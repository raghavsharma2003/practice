"""No reference model, output candidates, prompt IDs, or role information."""
from contextlib import contextmanager
import torch
from torch.nn.functional import normalize

def delta(x,op):
    if op=='damp':return -x
    if op=='clip':
        u=x.square().mean(-1,True).sqrt()*1.5
        return x.clamp(-u,u)-x
    norm=x.norm(dim=-1,keepdim=True)
    v=normalize(x,dim=-1)
    if op in ('trace3','trace8'):
        # Unit-valued mean of at most K strictly previous feature directions.
        n=int(op[5:])
        c=v.cumsum(1)
        window=c-torch.nn.functional.pad(c,(0,0,n,0))[:,:v.size(1)]
        prior=torch.cat((v[:,:1],normalize(window[:,:-1],dim=-1)),1)
        return norm*(prior-v)
    if op=='lag':return norm*(torch.cat((v[:,:1],v[:,:-1]),1)-v)
    # Lower triangular, independent per batch member. Includes the current token.
    avg=normalize(v.cumsum(1),dim=-1)
    if op=='mix':return norm*(avg-v)
    if op=='common':return -(x*avg).sum(-1,True)*avg
    if op=='tonic':return norm*avg
    raise KeyError(op)

@contextmanager
def intervene(net,m,rule,control=None,seed=0,start=0):
    handles=[]
    try:
        if rule is not None:
            kind,band,op,strength=rule
            n=len(net.layers)
            lo,hi={'early':(0,n//3),'middle':(n//3,2*n//3),'late':(2*n//3,n),
                   'body':(n//4,3*n//4),'all':(0,n)}[band]
            for j in range(lo,hi):
                layer=net.layers[j]
                if m in 'HgG':
                    site=layer.post_attention_layernorm if kind=='route' else layer.post_feedforward_layernorm
                elif kind=='route':
                    site=layer.linear_attn.out_proj if hasattr(layer,'linear_attn') else layer.self_attn.o_proj
                else:site=layer.mlp.down_proj
                rng=torch.Generator(device=next(site.parameters()).device)
                rng.manual_seed(seed*10000+j+(100000000*start if control=='noise' else 0))
                def perturb(module,inputs,y,g=rng):
                    x=y.float()
                    d=delta(x,op)
                    if control is not None:
                        b,t,h=x.shape
                        if control=='units':
                            take=torch.randperm(h,generator=g,device=y.device)[:h//8]
                            mask=x.new_zeros(h)
                            mask[take]=1
                            z=d*mask
                        else:
                            assert control=='noise' and b%2==0
                            z=torch.randn((b//2,t,h),generator=g,device=y.device).repeat_interleave(2,0)
                        d=d.norm(dim=-1,keepdim=True)*normalize(z,dim=-1)
                    return (x+strength*d).to(y.dtype)
                handles.append(site.register_forward_hook(perturb))
        yield
    finally:
        for h in handles:h.remove()

def rules():
    for site in ['route','mlp']:
        for band in ['early','middle','late','body','all']:
            for op,levels in [('damp',[.18,-.18]),('common',[.5,-.5]),('mix',[.12]),
                              ('lag',[.12]),('tonic',[.15,-.15]),('clip',[.30,-.30])]:
                for z in levels:yield (site,band,op,z)

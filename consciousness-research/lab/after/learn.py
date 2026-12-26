"""Only this module learns. It accepts a neutral token tensor and no test or label."""
from contextlib import contextmanager
from pathlib import Path
import sys,torch,numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'boundary'))
from engine import network,tokenizer

def create(m,device,chat=True):
    if m=='G':
        from transformers import Gemma3ForConditionalGeneration
        from download import root
        model,info=Gemma3ForConditionalGeneration.from_pretrained(root/('G1' if chat else 'G0'),dtype=torch.float32,
           attn_implementation='sdpa',output_loading_info=True,local_files_only=True)
        for k in ('missing_keys','mismatched_keys','error_msgs'):assert not info.get(k),(k,str(info[k])[:300])
        net,head=model.model.language_model,model.lm_head
    else:
        net,head=network(m,chat)
    assert getattr(net.config,'final_logit_softcapping',None) is None and head.bias is None
    for obj in (net,head):
        obj.requires_grad_(False).eval().to(device)
    return net,head

def layers(net):
    n=len(net.layers)
    return net.layers[n//4:3*n//4]

def params(net):
    result=[]
    for layer in layers(net):
        o=layer.self_attn.o_proj if hasattr(layer,'self_attn') else layer.linear_attn.out_proj
        result.extend((o.weight,layer.mlp.down_proj.weight))
    return result

@contextmanager
def pulse(net,m,gain,kind='gain',seed=17,unit_stats=None):
    """Post-normalization for Gemma. Last projection for Qwen. No hook touches future calls."""
    handles=[]
    try:
        if gain!=1.:
            for j,layer in enumerate(layers(net)):
                if m.lower()=='g':site=layer.post_attention_layernorm
                elif hasattr(layer,'linear_attn'):site=layer.linear_attn.out_proj
                else:site=layer.self_attn.o_proj
                rng=torch.Generator(device=next(site.parameters()).device).manual_seed(seed*100+j)
                mask=None
                if kind=='units':
                    d=net.config.hidden_size
                    mask=torch.zeros(d,device=rng.device)
                    mask[torch.randperm(d,device=rng.device,generator=rng)[:d//8]]=1.
                def perturb(module,inputs,y,rng=rng,mask=mask):
                    if kind=='gain':return y*gain
                    if kind=='detached':return y+(gain-1.)*y.detach()
                    if kind=='noise':z=torch.randn(y.shape,device=y.device,generator=rng,dtype=y.dtype)
                    elif kind=='units':z=y*mask
                    else:raise ValueError(kind)
                    # Controls match the norm at each local write (own trajectory).
                    ratio=y.detach().norm(dim=-1,keepdim=True)/z.detach().norm(dim=-1,keepdim=True).clamp_min(1e-12)
                    if unit_stats is not None and kind=='units':
                        unit_stats[0]+=int(((1.+(gain-1.)*ratio)<0).sum())
                        unit_stats[1]+=ratio.numel()
                    return y+(gain-1.)*z*ratio
                handles.append(site.register_forward_hook(perturb))
        yield
    finally:
        for h in handles:h.remove()

def norm(x):
    return torch.stack([a.detach().norm().double().square() for a in x]).sum().sqrt().item()

def logits(pair,b):
    net,head=pair
    h=net(input_ids=b,use_cache=False).last_hidden_state
    return head(h[:,7::8]).float()

def learn(pair,m,neutral,gain,kind='gain',seed=17,micro=2):
    """One gradient at the initial point. No optimizer state. Minibatches sum before scaling."""
    net,head=pair
    weights=params(net)
    loss=0.
    assert len(neutral)%micro==0
    for p in weights:p.requires_grad_(True)
    try:
        for packet,b in enumerate(neutral.split(micro)):
            with torch.no_grad():teacher=logits(pair,b).log_softmax(-1)
            # Separate Gaussian stream per packet. A unit mask remains fixed across packets.
            stream=stream_seed(seed,packet,kind)
            with pulse(net,m,gain,kind,stream):
                current=logits(pair,b).log_softmax(-1)
                part=(teacher.exp()*(teacher-current)).sum(-1).mean()*len(b)/len(neutral)
                part.backward()
                loss+=part.detach().item()
        grad=[p.grad.detach() for p in weights]
    finally:
        for p in weights:
            p.grad=None
            p.requires_grad_(False)
    stats=dict(kl=loss,weight_norm=norm(weights),grad_norm=norm(grad))
    assert loss>=0 and np.isfinite(stats['grad_norm']) and stats['grad_norm']>0
    return grad,stats

@torch.no_grad()
def put(net,original,grad,amount):
    for x,y,d in zip(params(net),original,grad,strict=True):
        x.copy_(y)
        if amount:x.add_(d,alpha=-amount)

@torch.no_grad()
def divergence(pair,tokens,ref):
    pred=logits(pair,tokens).log_softmax(-1)
    return (ref.exp()*(ref-pred)).sum(-1).mean().item()

def stream_seed(seed,packet,kind):
    return seed+1_000_003*packet if kind=='noise' else seed

@torch.no_grad()
def reference(pair,tokens,micro=2):
    return [logits(pair,b).log_softmax(-1) for b in tokens.split(micro)]

@torch.no_grad()
def probe_loss(pair,m,tokens,targets,kind,seed,micro=2):
    loss=0.
    for packet,(b,ref) in enumerate(zip(tokens.split(micro),targets,strict=True)):
        with pulse(pair[0],m,1.25,kind,stream_seed(seed,packet,kind)):
            loss+=divergence(pair,b,ref)*len(b)/len(tokens)
    return loss

@torch.no_grad()
def displacement(net,original):
    return norm(x-y for x,y in zip(params(net),original,strict=True))

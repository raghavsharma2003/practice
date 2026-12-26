"""Factorize a single supervised update. No eval inputs, role ids or answer tokens."""
from contextlib import contextmanager
import torch

def sites(net,band,branch):
    n=len(net.layers)
    lo,hi={'late':(3*n//4,n),'middle':(n//2,3*n//4),'early':(n//4,n//2)}[band]
    def output(layer):
        return layer.self_attn.o_proj if hasattr(layer,'self_attn') else layer.linear_attn.out_proj
    if branch not in ('mlp','routing'):raise ValueError(branch)
    return [l.mlp.down_proj if branch=='mlp' else output(l) for l in net.layers[lo:hi]]

def last(y,mask):
    return y[torch.arange(len(y),device=y.device),mask.sum(1)-1]

def capture(pair,b,ids,modules):
    # Rows are independent. One backward pass gives each row's d(left-right)/d(site).
    net,head=pair
    assert not any(p.requires_grad for p in net.parameters())
    a,d,handles=[],[],[]
    def read(mod,inputs,y):
        a.append(inputs[0].detach())
        if not y.requires_grad:y=y.detach().requires_grad_(True)
        d.append(y)
        return y
    try:
        for s in modules:handles.append(s.register_forward_hook(read))
        h=last(net(**b,use_cache=False).last_hidden_state,b.attention_mask)
        scores=head(h).float().gather(1,ids)
        gap=scores[:,0]-scores[:,1]
        grads=torch.autograd.grad(gap.sum(),d)
    finally:
        for x in handles:x.remove()
    assert len(a)==len(modules)
    return gap.detach(),list(zip(a,grads,strict=True))

def inverse(a,strength):
    # Ridge inverse on a sample Gram. Relative damping makes scaling immaterial.
    g=a@a.T
    reg=g.diagonal().mean().clamp_min(1e-16)*strength
    g.diagonal().add_(reg)
    return torch.linalg.solve(g,a)*reg

def eligibility(a,d,mask,rule):
    if rule.startswith('full'):
        # Complete eligibility sums the derivative over every contributing token.
        idx=mask.bool()
        row=idx.nonzero()[:,0]
        a,d=a[idx].float(),d[idx].float()
        rule=rule[4:] or 'ordinary'
    else:
        row=torch.arange(len(a),device=a.device)
        d=last(d,mask).float()
        if rule.startswith('trace'):
            age=(mask.sum(1,keepdim=True)-1-torch.arange(a.shape[1],device=a.device)).clamp_min(0)
            w=mask*(.8**age)
            a=(w[:,None,:]@a.float()).squeeze(1)/w.sum(1,keepdim=True)
            rule=rule[5:] or 'ordinary'
        else:a=last(a,mask).float()
    if rule=='center':a=a-a.mean(0)
    elif rule=='dual':a,d=a-a.mean(0),d-d.mean(0)
    elif rule=='response':d=d-d.mean(0)
    elif rule=='balance':a,d=[torch.nn.functional.normalize(z) for z in (a,d)]
    elif rule=='burst':
        # Prefer activity unusual for this input unit over the current batch.
        u=a-a.mean(0)
        a=u*(u.abs()>u.square().mean(0).sqrt()*1.5)
    elif rule.startswith('ridge'):a=inverse(a,float(rule[5:]))
    elif rule=='both':a,d=inverse(a,.1),inverse(d,.1)
    elif rule=='shrink':
        # Sublinear per-feature gain attenuates unusually strong common activity.
        a=a/a.square().mean(0).sqrt().clamp_min(1e-6).sqrt()
    elif rule not in ('ordinary','flat','root'):raise ValueError(rule)
    return a,d,row

def factors(traces,mask,gap,signs,rule):
    # signs supplies the teaching labels, +1 for left. No role information is used.
    err=torch.sigmoid(-signs*gap)
    if rule in ('flat','fullflat'):err=torch.ones_like(err)
    if rule in ('root','fullroot'):err=err.sqrt()
    scalar=signs*err
    out=[]
    for a,d in traces:
        u,v,i=eligibility(a,d,mask,rule)
        out.append((u,v[None,:,:]*scalar[:,i,None]))
    return out

def length(fs):
    # ||V^T U||_F^2 without materializing dense updates
    return sum((((u@u.T)*(v@v.transpose(-1,-2))).double().sum((-1,-2)))
               for u,v in fs).clamp_min(1e-24).sqrt().float()

@contextmanager
def write(modules,fs,alpha):
    """Batched read-only W + alpha * V^T U on ALL positions. No training cache."""
    handles=[]
    try:
        for module,(u,v) in zip(modules,fs,strict=True):
            def add(m,args,y,u=u,v=v):
                x=args[0]
                assert x.shape[0]%len(alpha)==0 and len(v)==len(alpha)
                # Keep the rank update in float, round at output for bf16 backbones.
                z=x.reshape(len(alpha),-1,x.shape[-1]).float()
                change=(z@u.T).bmm(v)*alpha[:,None,None]
                return (y.float()+change.view_as(y)).to(y.dtype)
            handles.append(module.register_forward_hook(add))
        yield
    finally:
        for h in handles:h.remove()

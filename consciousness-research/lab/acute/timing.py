"""Relative timing of the two multiplicative branches. No token or label inputs."""
from contextlib import contextmanager
import torch
from torch.nn.functional import normalize

def previous(v):
    prior=normalize(v[:,:-1],dim=-1)*v[:,1:].norm(dim=-1,keepdim=True)
    return torch.cat([v[:,:1],prior],1)

def proposed(g,u,operation):
    x=g*u
    if operation=='damp':return -x
    if operation=='product':return previous(x)-x
    gate=previous(g)*u
    branch=g*previous(u)
    op=operation.removesuffix('_tangent')
    if op.startswith('relative'):
        fraction=float(op[8:])
        assert 0<=fraction<=1
        z=(branch-x)-fraction*(gate-x)
    elif op.startswith('gatelag_'):
        fraction=float(op[8:])
        assert 0<=fraction<=1
        z=(gate-x)-fraction*(branch-x)
    elif op=='apart':z=gate-branch
    elif op=='together':z=(gate-x)+(branch-x)
    elif op=='gate':z=gate-x
    elif op=='branch':z=branch-x
    else:raise ValueError(operation)
    if operation!=op:
        v=normalize(x,dim=-1)
        z=z-(v*z).sum(-1,True)*v
    return z

def mask_change(d,seed,layer,offset,control):
    if control is None:return d
    b,t,n=d.shape
    gen=torch.Generator(device=d.device).manual_seed(seed*10000+layer+(100000000*offset if control=='noise' else 0))
    if control in ('units','reflect','dilute'):
        idx=torch.randperm(n,generator=gen,device=d.device)[:n//8]
        mask=d.new_zeros(n)
        mask[idx]=1
        z=d*mask
    else:
        assert b%2==0 and control=='noise'
        z=torch.randn((b//2,t,n),device=d.device,generator=gen).repeat_interleave(2,0)
    value=normalize(z,dim=-1)*d.norm(dim=-1,keepdim=True)
    if control in ('reflect','dilute'):
        # c=cos(d,value) equals the fraction of the norm retained by masking d.
        # When both norms vanish, the choice c=0 is immaterial.
        c=z.norm(dim=-1,keepdim=True)/d.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        if control=='dilute':return c*d
        return 2*c*d-value
    return value

def schedule(mode,mask,source=False):
    """Scheduled relative to readout. Source-only calls stop before the silent tail."""
    if mode=='phase':return None
    if mode=='last':k=0
    elif mode.startswith('past'):k=int(mode[4:])
    else:raise ValueError(mode)
    assert k in [0,1,4,8]
    remaining=mask.sum(1,keepdim=True)-1-torch.arange(mask.size(1),device=mask.device)
    if source:
        return mask.bool() if k else torch.zeros_like(mask,dtype=torch.bool)
    return (remaining>=k) if k else (remaining==0)

@contextmanager
def hook(net,rule,control=None,seed=0,offset=0,verify=False,active=None):
    handles=[]
    try:
        if rule:
            _,band,op,amount=rule
            n=len(net.layers)
            start,end={'early':(0,n//3),'middle':(n//3,2*n//3),'late':(2*n//3,n),
                       'body':(n//4,3*n//4),'all':(0,n)}[band]
            for j in range(start,end):
                mlp=net.layers[j].mlp
                state={}
                def capture_gate(module,args,y,record=state,act=mlp.act_fn):
                    record['g']=act(y)
                def capture_up(module,args,y,record=state):
                    record['u']=y
                def change(module,args,record=state,layer=j):
                    g=record.pop('g')
                    u=record.pop('u')
                    x=args[0]
                    if verify:assert torch.equal(g*u,x)
                    d=proposed(g.float(),u.float(),op)
                    d=normalize(d,dim=-1)*x.float().norm(dim=-1,keepdim=True)
                    v=mask_change(d,seed,layer,offset,control)
                    if active is not None:
                        assert active.shape==x.shape[:2]
                        v=v*active[:,:,None]
                        if verify:d=d*active[:,:,None]
                    if verify:
                        assert torch.isfinite(v).all()
                        if control=='dilute':assert (v.norm(dim=-1)<=d.norm(dim=-1)+1e-5).all()
                        else:assert torch.allclose(d.norm(dim=-1),v.norm(dim=-1),rtol=1e-4,atol=1e-5)
                    return ((x.float()+float(amount)*v).to(x.dtype),)
                handles.append(mlp.gate_proj.register_forward_hook(capture_gate))
                handles.append(mlp.up_proj.register_forward_hook(capture_up))
                handles.append(mlp.down_proj.register_forward_pre_hook(change))
        yield
    finally:
        for h in handles:h.remove()

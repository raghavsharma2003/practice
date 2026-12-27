"""Relative timing of the two multiplicative branches. No token or label inputs."""
from contextlib import contextmanager
import torch
from torch.nn.functional import normalize

def previous(v):
    prior=normalize(v[:,:-1],dim=-1)*v[:,1:].norm(dim=-1,keepdim=True)
    return torch.cat([v[:,:1],prior],1)

def proposed(g,u,operation):
    x=g*u
    if '/' in operation:
        op,event=operation.split('/')
        proposal=proposed(g,u,op)
        now=g>0
        prior=torch.cat((now[:,:1],now[:,:-1]),1)
        if event=='entered':include=now & ~prior
        elif event=='left':include=prior & ~now
        elif event=='stayed':include=prior & now
        elif event=='switched':include=prior ^ now
        elif event=='opposes':include=x*proposal<0
        elif event=='supports':include=x*proposal>0
        elif event=='weaker':include=abs(g)<previous(g).abs()
        elif event=='stronger':include=abs(g)>previous(g).abs()
        else:raise ValueError(event)
        return proposal*include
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

def mask_change(d,seed,layer,offset,control,current=None,clock=None):
    if isinstance(seed,tuple):
        # Identical scalar-seed operation per prompt when regrouping two donors.
        assert control in ('sign_1','lag_8') and len(seed)==len(d)
        return torch.cat([mask_change(d[i:i+1],s,layer,offset,control)
                          for i,s in enumerate(seed)])
    if control is None:return d
    if control=='negate':return -d
    b,t,n=d.shape
    gen=torch.Generator(device=d.device).manual_seed(seed*10000+layer+(100000000*offset if control=='noise' else 0))
    if '_' in control:
        group,part=control.split('_')
        denom=int(part)
        assert denom in (1,2,4,8,16,32,64)
        if denom>1:
            idx=torch.randperm(n,generator=gen,device=d.device)[:n//denom]
            mask=d.new_zeros(n)
            mask[idx]=1
        else:mask=1.
        if group=='lag':z=d
        elif group=='reverse':z=-d
        elif group=='sign':
            # One perturbation of the connection signs per layer, shared across time.
            gen.manual_seed(1200000000+seed*10000+layer)
            z=d*(2*torch.randint(2,(n,),generator=gen,device=d.device)-1)
        elif group in ('gauss','local','circle'):
            # One direction per layer and time, shared by all roles and branches.
            gen.manual_seed(2200000000+seed*10000+layer)
            assert t<=128
            z=torch.randn((1,128,n),generator=gen,device=d.device)[:,:t]
            if clock is not None:
                # Left padding changes physical columns only. Keep the draw tied to token time.
                z=z[0][clock.clamp_min(0)]
            if group=='local':z=z*(d!=0)
            if group=='circle':
                # Randomize just the component perpendicular to the current product on support.
                keep=(d*mask)!=0
                e=normalize(current*keep,dim=-1)
                delta=d*mask
                radial=e*(e*delta).sum(-1,True)
                residue=delta-radial
                tangent=z*keep
                tangent=tangent-e*(e*tangent).sum(-1,True)
                size=residue.norm(dim=-1,keepdim=True)
                z=radial+normalize(tangent,dim=-1)*size
                z=torch.where(size<=1.e-5*delta.norm(dim=-1,keepdim=True),delta,z)
        else:raise ValueError(group)
        return normalize(z*mask,dim=-1)*d.norm(dim=-1,keepdim=True)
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
    assert k in [0,1,4,6,8,10,12,13]
    remaining=mask.sum(1,keepdim=True)-1-torch.arange(mask.size(1),device=mask.device)
    if source:
        return mask.bool() if k else torch.zeros_like(mask,dtype=torch.bool)
    return (remaining>=k) if k else (remaining==0)

def stable(d,size):
    norm=d.norm(dim=-1,keepdim=True)
    tiny=norm<=1.e-5*size
    return torch.where(tiny,0.,normalize(d,dim=-1)*size),tiny & (norm>0)

def observe(store,valid,small,x,y,v,strength):
    # Called after deciding the return value. No data re-enters the network.
    active=valid & (v.norm(dim=-1)>0)
    delta=y.float()-x.float()
    intended=strength*v
    ratio=delta.norm(dim=-1)/intended.norm(dim=-1).clamp_min(1.e-12)
    similarity=(normalize(delta,dim=-1)*normalize(intended,dim=-1)).sum(-1)
    store.append(torch.stack([valid.sum(),(valid&small.squeeze(-1)).sum(),active.sum(),
                (active&(ratio==0)).sum(),(active*ratio).sum(),(active*similarity).sum(),
                ratio.masked_fill(~active,torch.inf).min(),ratio.masked_fill(~active,0.).max(),
                similarity.masked_fill(~active,torch.inf).min()]))

def summarize_trace(log):
    if not log:return None
    x=torch.stack(log).double()
    n,t,a,l,r,c=x.sum(0)[:6].tolist()
    assert a>0
    return dict(total=int(n),suppressed=int(t),active=int(a),lost=int(l),
                mean_ratio=r/a,mean_cosine=c/a,min_ratio=x[:,6].min().item(),
                max_ratio=x[:,7].max().item(),min_cosine=x[:,8].min().item())

@contextmanager
def hook(net,rule,control=None,seed=0,offset=0,verify=False,active=None,telemetry=None,valid=None,clock=None):
    handles=[]
    try:
        if rule:
            _,band,op,amount=rule
            byrow=isinstance(amount,list)
            if byrow:
                assert telemetry is None and active is not None and len(amount)==len(active)
                scale=torch.tensor(amount,device=active.device,dtype=torch.float32)[:,None,None]
            else:scale=float(amount)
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
                    d,small=stable(d,x.float().norm(dim=-1,keepdim=True))
                    v=mask_change(d,seed,layer,offset,control,current=x.float() if control and control.startswith("circle_") else None,clock=clock)
                    if active is not None:
                        assert active.shape==x.shape[:2]
                        v=v*active[:,:,None]
                        if verify:d=d*active[:,:,None]
                    if verify:
                        assert torch.isfinite(v).all()
                        if control=='dilute':assert (v.norm(dim=-1)<=d.norm(dim=-1)+1e-5).all()
                        else:assert torch.allclose(d.norm(dim=-1),v.norm(dim=-1),rtol=1e-4,atol=1e-5)
                    y=(x.float()+scale*v).to(x.dtype)
                    if telemetry is not None:observe(telemetry,valid,small,x,y,v,float(amount))
                    return (y,)
                handles.append(mlp.gate_proj.register_forward_hook(capture_gate))
                handles.append(mlp.up_proj.register_forward_hook(capture_up))
                handles.append(mlp.down_proj.register_forward_pre_hook(change))
        yield
    finally:
        for h in handles:h.remove()

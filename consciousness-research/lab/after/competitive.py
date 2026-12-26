"""Learning gates using presynaptic or downstream similarity only, blind to the roles."""
import torch
from plasticity import last,inverse

def similarity(x,power):
    # Sign-invariant. A swapped label flips a gradient direction, not the neighborhood.
    a=torch.nn.functional.normalize(x,dim=-1)
    return (a@a.T).abs().pow(power)

def mix(x,weights,strength):
    assert 0<=strength<=1
    return x-strength*((weights/weights.sum(1,keepdim=True).clamp_min(1e-16))@x)

def geometry(traces,mask):
    return [(last(a,mask).float(),last(d,mask).float()) for a,d in traces]

def kernel(pairs):
    # Per-row gap Jacobian Gram for the final-position writing sites.
    return sum((a@a.T)*(d@d.T) for a,d in pairs)

def step(gap,signs,kind):
    err=torch.sigmoid(-signs*gap)
    if kind=='ce':return signs*err
    if kind=='equal':return signs
    if kind=='root':return signs*err.sqrt()
    if kind=='square':return signs-gap
    raise ValueError(kind)

def local_update(pairs,gap,signs,recipe):
    name,scale,kind=recipe.split(':')
    scale=float(scale)
    weights=step(gap,signs,kind)
    out=[]
    if name=='tangent':
        k=kernel(pairs)
        damp=scale*k.diagonal().mean()
        k.diagonal().add_(damp)
        weights=torch.linalg.solve(k,weights.T).T*damp
    if name=='global':
        w=torch.stack([similarity(d,2) for a,d in pairs]).mean(0)
    for a,d in pairs:
        if name=='tangent':u=a
        elif name=='global':u=mix(a,w,scale)
        elif name=='mean':u=a-scale*a.mean(0)
        elif name=='pre':u=mix(a,similarity(a,2),scale)
        elif name in ('local','sharp','decorrelate','project'):
            w=similarity(d,8 if name=='sharp' else 2)
            u=mix(a,w,scale)
            if name=='decorrelate':u=inverse(u,.1)
            if name=='project':
                # Suppress the subspace of common features when reading the contrast.
                shared=mix(a,w,1.)
                common=a-shared
                u=u-(u@common.T)@inverse(common,.1)/(common.square().sum(1).mean()*.1).clamp_min(1e-20)
        elif name=='ridge':u=inverse(a,scale)
        elif name=='raw':u=a
        else:raise ValueError(name)
        out.append((u,weights[:,:,None]*d[None,:,:]))
    return out

def test():
    torch.manual_seed(711)
    pairs=[(torch.randn(12,20,dtype=torch.double),torch.randn(12,18,dtype=torch.double)) for _ in range(3)]
    g=torch.randn(12,dtype=torch.double)
    s=torch.sign(torch.randn(4,12))
    k=kernel(pairs)
    dense=torch.cat([torch.einsum('ij,ik->ijk',a,d).flatten(1) for a,d in pairs],1)
    torch.testing.assert_close(k,dense@dense.T)
    for rule in ['local:1:ce','global:1:ce','project:1:ce','tangent:0.1:ce','decorrelate:0.9:root']:
        ref=local_update(pairs,g,s,rule)
        c=torch.sign(torch.randn(12))
        # Orient each binary contrast arbitrarily. The write must not change.
        changed=local_update([(a,d*c[:,None]) for a,d in pairs],g*c,s*c,rule)
        for (a,d),(b,e) in zip(ref,changed,strict=True):
            torch.testing.assert_close(d.transpose(1,2)@a,e.transpose(1,2)@b)
    print('PASS dense tangent Gram and invariance to option reindexing')
if __name__=='__main__':test()

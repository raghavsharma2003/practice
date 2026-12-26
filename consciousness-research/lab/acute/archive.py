"""Store winning ranks plus enough block sums to audit task effects offline."""
import torch
from measure import winners,Gauge,scale

def numerics(z,b,lp):
    # Lines contain 32 leading tokens and all tail contributions by vocab block.
    z=z.double()
    q=z.log_softmax(1)
    winner,tie=winners(z)
    def total(x):
        return torch.stack([v.sum(1) for v in x.split(16384,1)],1).tolist()
    return dict(ids=winner.tolist(),tie=tie.tolist(),values=z.gather(1,winner).tolist(),
                target=b.gather(1,winner).tolist(),mass=total(q.exp()),
                bc=total((q.exp()*b).sqrt()),kl=total(lp.exp()*(lp-q)))

def baseline(base,g):
    return dict(clean=numerics(g.clean,g.b,g.lp),base=numerics(base,g.b,g.lp))

def record(g,z,dose):
    if dose:
        z,a=scale(g.clean,z,dose)
    else:
        a=torch.ones(len(z),device=z.device)
    return dict(dose=dose,alpha=a.tolist(),**numerics(z,g.b,g.lp))

def crossed(g,z):
    dz=z.double()-g.clean.double()
    assert len(dz)%2==0
    return g.clean.double()+dz[torch.arange(len(dz),device=dz.device)^1]

def compact(g,z,dose):
    if dose:
        z,a=scale(g.clean,z,dose)
    else:
        a=torch.ones(len(z),device=z.device)
    return dict(dose=dose,alpha=a.tolist(),**{k:v.tolist() for k,v in g.stats(z).items()})

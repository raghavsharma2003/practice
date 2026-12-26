"""Order-constrained Hellinger projection. Input order given by logits, exact ties retained."""
import numpy as np
from scipy.optimize import isotonic_regression, brentq


def h2(p,q):
    return .5*np.square(np.sqrt(p)-np.sqrt(q)).sum()


class Cone:
    def __init__(self, logits):
        self.order=np.argsort(-logits,kind='stable')
        levels=logits[self.order]
        self.starts=np.r_[0,1+np.flatnonzero(levels[1:]!=levels[:-1])]
        self.count=np.diff(np.r_[self.starts,len(levels)])

    def project(self, v):
        means=np.add.reduceat(v[self.order],self.starts)/self.count
        fit=isotonic_regression(means,weights=self.count,increasing=False).x
        out=np.empty_like(v,dtype=float)
        out[self.order]=np.repeat(fit,self.count)
        return out/np.linalg.norm(out)

    def nearest(self,b,p=None,dose=None):
        y=np.sqrt(b)
        a=self.project(y)
        if dose is None or h2(p,a*a)<=dose:return a*a
        if dose<=0:return p.copy()
        x=np.sqrt(p)
        def at(t):return x if t==1 else self.project((1-t)*y+t*x)
        def gap(t):return .5*np.square(at(t)-x).sum()-dose
        r=at(brentq(gap,0.,1.,xtol=1e-12))
        return r*r

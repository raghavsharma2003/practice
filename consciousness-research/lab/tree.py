"""Exact small finite-tree oracle. Nodes are (conditional law, list of children), leaves None."""
import numpy as np
from scipy.optimize import brentq
from ceiling import Cone,h2

def joint(node):
    if node is None:return np.ones(1)
    law,children=node
    return np.concatenate([a*joint(c) for a,c in zip(law,children,strict=True)])

def best(node,weights):
    if node is None:
        assert len(weights)==1
        return weights[0],np.ones(1)
    law,children=node
    offset=0
    roots=[]
    values=[]
    for child in children:
        size=len(joint(child))
        value,root=best(child,weights[offset:offset+size])
        roots.append(root)
        values.append(value)
        offset+=size
    assert offset==len(weights)
    v=np.array(values)
    z=Cone(law).project(v)
    return z@v,np.concatenate([r*g for r,g in zip(roots,z,strict=True)])

def oracle(node,b,d):
    p=joint(node)
    def at(t):
        if t==1:return p
        value,z=best(node,(1-t)*np.sqrt(b)+t*np.sqrt(p))
        return z*z
    q=at(0)
    if h2(q,p)<=d:return q
    if d<=0:return p
    return at(brentq(lambda t:h2(at(t),p)-d,0.,1.))

if __name__=='__main__':
    c=(np.array([.8,.2]),[None,None])
    model=(np.array([.6,.4]),[c,c])
    p=joint(model)
    base=np.array([.48,.12,.004,.396])
    local=np.array([.48,.12,.2,.2])
    q=oracle(model,base,1.)
    # Optimal second subtree is tied. Relative first-branch mass
    # increases despite conditional agreement at the first step.
    f=(np.sqrt(.01)+np.sqrt(.99))/np.sqrt(2)
    a=.6/(.6+.4*f*f)
    np.testing.assert_allclose(q,[.8*a,.2*a,(1-a)/2,(1-a)/2])
    assert a>.6 and h2(base,q)<h2(base,local)
    bounded=oracle(model,base,.01)
    assert abs(h2(p,bounded)-.01)<1e-10
    print('joint',q,'local loss',h2(base,local),'joint loss',h2(base,q),'bounded',bounded)

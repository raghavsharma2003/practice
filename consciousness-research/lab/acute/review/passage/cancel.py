"""Blind referee's two-block construction. No pulse effect via the winning projection."""
import numpy as np

def success(g):
    first,second=g
    return first<0<second

e=np.eye(4)
w=e[0]+2*e[1]
d=-3*e[0]+1.5*e[1]
assert d@w==0

# The first sender contribution is q. The retained space omits it.
# The second sender contribution is d, with receiver already carrying q.
def margins(q_fraction,second):
    p=w@second
    return (1-2*q_fraction+p,-1+2*q_fraction-p)

zero=np.zeros(4)
assert success(margins(1,d))
assert not success(margins(0,zero))
assert success(margins(0,d*e[0]))
assert not success(margins(1,d*e[1]))
assert success(margins(1,zero))
assert not success(margins(0,d))
print('signed gaps, first negative and second positive means two successes')
for k,v in [('original',margins(1,d)),('retained',margins(0,d*e[0])),
            ('remainder',margins(1,d*e[1])),('first alone',margins(1,zero)),('last alone',margins(0,d))]:
    print(k,*v)

# In a larger space sample the exact marginal of an isotropic rotation
# of u that fixes d and M e3 + q e1. Coordinates outside e1,e2,e3
# see zero readout. Conditional means and norms need no sampled matrix.
def randomized(q):
    M=1000
    A=M*e[2]+q*e[0]
    Q=np.linalg.qr(np.stack((A,d),axis=1))[0]
    u=d*e[0]
    fixed=Q@(Q.T@u)
    amplitude=np.linalg.norm(u-fixed)*np.linalg.norm(w-Q@(Q.T@w))
    rng=np.random.default_rng(214344+q)
    v=2*rng.beta((4096-3)/2,(4096-3)/2,100000)-1
    assert abs(w@fixed)<.01
    return q*(1+w@fixed+amplitude*v)
assert min(randomized(1))>0 and max(randomized(-1))<0
print('Matched rotations do not pass either direction in the simulation')

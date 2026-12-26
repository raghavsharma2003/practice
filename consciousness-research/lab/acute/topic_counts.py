"""Integer multiplicities for sums divided by sums. Preserve exact cancellations at zero."""
import numpy as np

def counts(w):
    w=np.asarray(w)
    n=w.shape[1]
    if np.allclose(w.sum(1),1.):w=w*n
    c=np.rint(w)
    assert np.max(abs(w-c))<1.e-9 and (c>=0).all() and (c.sum(1)==n).all()
    return c

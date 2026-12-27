"""Linear percentile of bounded integer ratios, interpolated exactly at each reported rank."""
from fractions import Fraction
import numpy as np

def bounds(num,den,divisor):
    num,den=np.asarray(num),np.asarray(den)
    assert num.ndim==den.ndim==1 and num.shape==den.shape and len(num)
    assert (num==np.rint(num)).all() and (den==np.rint(den)).all()
    assert (den>0).all() and den.max()<100000 and (abs(num)<=2*den).all()
    # Distinct reduced fractions differ by more than 1e-10, many orders of
    # magnitude beyond the rounding error for an absolute value at most two.
    idx=np.argsort(num/den)
    def value(i):
        j=idx[i]
        return Fraction(int(num[j]),int(den[j]))
    def q(a,b):
        i,r=divmod((len(num)-1)*a,b)
        x=value(i)
        if r:x=((b-r)*x+r*value(i+1))/b
        return float(x)
    return q(1,40),q(39,40),q(1,divisor)

if __name__=='__main__':
    a=np.r_[-np.ones(625),np.ones(99375)]
    b=np.r_[np.ones(625),159*np.ones(99375)]
    print('ordinary interpolation',np.quantile(a/b,.025/4),'exact',bounds(a,b,160)[2])
    assert bounds(a,b,160)[2]==0
    rng=np.random.default_rng(5009)
    for _ in range(100):
        den=rng.integers(1,500,1000)
        num=rng.integers(-2*den,2*den+1)
        for k in (160,240):
            np.testing.assert_allclose(bounds(num,den,k),np.quantile(num/den,[.025,.975,1/k]),atol=1e-12,rtol=0)
    print('PASS bound signs and random ratio checks')

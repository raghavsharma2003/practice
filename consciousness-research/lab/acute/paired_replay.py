"""Fresh worker checks for raw output streams and model arrays. Include named arrays and environment."""
import sys,hashlib
from pathlib import Path
import numpy as np
from trial_replay import compare
from analyze import write

def arrays(a,b):
    with np.load(a) as x,np.load(b) as y:
        if a.name.endswith('.order.npz'):
            expected={'own','cross','first','special'}
        else:
            assert a.name.endswith('.tangent.npz')
            expected={'layers','seeds','coeff','gap','projections','decisions','groups','regions'}
        assert set(x)==set(y)==expected
        for name in sorted(x):
            v,w=x[name],y[name]
            assert v.shape==w.shape and v.dtype==w.dtype
            def digest(z):return hashlib.sha256(z.tobytes()).hexdigest()
            same=digest(v)==digest(w)
            if np.issubdtype(v.dtype,np.number):
                assert np.isfinite(v).all() and np.isfinite(w).all()
            yield dict(file=a.name+'#'+name,bytes_first=v.nbytes,bytes_repeat=w.nbytes,
                       sha256_first=digest(v),sha256_repeat=digest(w),first_different_line='',exact=same)

def audit(study,m):
    a=Path('outputs')/study
    b=Path('outputs')/(study+'_replay')
    raw={'yoked':'rowdose','order':'order','forecast':'broad','tangent':'tangent','stranger':'stranger','incremental':'incremental','far_predict':'tangent','price':'price'}[study]
    name=m+'.'+raw
    env=name+'.environment.txt'
    checks=[compare(a/env,b/env)]
    if study in ('yoked','forecast','stranger','price','incremental'):
        file=name+'.txt.gz'
        checks.append(compare(a/file,b/file))
    else:
        file=name+'.npz'
        checks.extend(arrays(a/file,b/file))
    write(checks,b/(m+'.checks.csv'))
    for row in checks:print(row['file'],row['bytes_first'],row['exact'])
    assert all(x['exact'] for x in checks)

if __name__=='__main__':
    for m in sys.argv[2:]:audit(sys.argv[1],m)

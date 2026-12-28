"""Check both secondary computations against the independent path on raw arrays."""
import csv,math,sys
from pathlib import Path

def table(p,cols):
    with Path(p).open() as f:
        z=list(csv.DictReader(f))
    t={tuple(r[c] for c in cols):r for r in z}
    assert len(t)==len(z)>0
    return t

def check(m,path):
    root=Path('outputs/unsaid')
    raw=table(path,('idx','view','query'))
    main=table(root/f'{m}.again.csv',('id','view','query'))
    sampling=table(root/f'{m}.sampling.csv',('id',))
    assert raw.keys()==main.keys()=={(i,v,q) for i, in sampling for v in ('last','whole') for q in ('24','25')}
    for key,r in raw.items():
        z=main[key]
        a=sampling[key[:1]]
        assert r['model']==z['model']==m and r['group']==z['group']==a['group']
        def equal(k,x):
            assert math.isclose(float(x),float(r[k]),rel_tol=1e-11,abs_tol=1e-11),(key,k,x,r[k])
        for k,j in zip('own partner net pair reverse p_own p_partner p_net p_sum contrast rank'.split(),
                    'own partner net both swapped own_p partner_p net_p options_p margin rank'.split(),strict=True):
            equal(k,z[j])
        for k,j in zip('pre1 report1 gap1 pre3_lo pre3_hi report3_lo report3_hi gap3_lo gap3_hi'.split(),
                    'natural1 report1 gap1 natural3lo natural3hi report3lo report3hi gap3lo gap3hi'.split(),strict=True):
            if r['view']=='whole':equal(k,a[j])
            else:assert r[k]==''
    print('PASS',m,len(raw),'open-ended rows and',len(sampling),'matched sampling games')

if __name__=='__main__':check(*sys.argv[1:])

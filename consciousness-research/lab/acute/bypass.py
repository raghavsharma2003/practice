"""Sensitivity of the single-role explanation to perturbing the narrative law itself."""
import math,sys,csv
from pathlib import Path
from analyze import write

def penalty(d):
    assert 0<=d<=1
    if not d:return 0.
    if d>=.5:return 1.
    return min(1.,d-d*math.log2(d)-(1-d)*math.log2(1-d))

def minimum(v):
    if v<=0:return 0.
    lo,hi=0.,.5
    for _ in range(60):
        md=(lo+hi)/2
        if penalty(md)<v:lo=md
        else:hi=md
    return lo

def convert(row):
    assert row['contrast']=='V'
    v=float(row['mc_lower38'])
    return dict(group=row['group'],seed=row['seed'],observed=float(row['mean']),lower=v,
          bits=max(0,v),min_tv=minimum(v),
          **{'bits_per_mille_'+str(j):max(0,v-penalty(j/1000)) for j in [1,5,10,20]})

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':
            assert minimum(-.01)==0.
            for i in range(1,1001):
                assert abs(penalty(minimum(i/1000))-i/1000)<1e-10
            print('PASS',minimum(.1),penalty(.01))
        else:
            p=Path('outputs/channel')
            with (p/(m+'.witness.csv')).open() as f:
                values=[convert(r) for r in csv.DictReader(f) if r['contrast']=='V']
            assert len(values)==10
            write(values,p/(m+'.sensitivity.csv'))
            print(m,values[0])

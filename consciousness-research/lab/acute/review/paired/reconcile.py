"""Check each blinded packet, including both definitions of eligibility."""
from pathlib import Path
import csv,math
folder=Path('review/paired')
mapping={z[0][:-4]:z[1:] for z in (s.split() for s in (folder/'mapping.txt').read_text().splitlines())}
assert len(mapping)==20 and len({tuple(k) for k in mapping.values()})==20
checks=[]
for v in csv.DictReader((folder/'story_audit.csv').open()):
    m,g,seed=mapping.pop(v['arm'])
    table=Path('outputs/order')/(m+'.twostories.csv')
    for r in csv.DictReader(table.open()):
        if (r['group'],r['seed'],r['reader'])!=(g,seed,'both') or r['decoder']=='first':continue
        suffix='_same1' if r['same_first']=='True' else ''
        name=('other' if r['decoder']=='clean' else 'optimal')+'_acc_HH'
        a,b=(float(r['accuracy']),float(v[name+suffix]))
        assert math.isclose(a,b,rel_tol=0,abs_tol=1.e-12)
        if r['decoder']=='clean':
            a,b=(float(r['event']),float(v['joint_HH'+suffix]))
            assert math.isclose(a,b,rel_tol=0,abs_tol=1.e-12)
        checks.append(1)
    if g=='lag_1':
        print(m,[(k,v['other_acc_HH_'+k]) for k in ('same1_nostop','same1_nostop_drop_strongest_step')])
assert not mapping and len(checks)==80
print('PASS 80 accuracies and 40 event probabilities')

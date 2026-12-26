from capacity_stats import decide,thresholds,valid
from capacity_run import plan
import numpy as np
s=plan('H')
flags={(x,k):True for x in [0]+s['levels'] for k in ('raw','0.15','0.08')}
assert decide(s,flags)==(.46,.15)
flags[.34,'0.15']=False
assert decide(s,flags)==(.30,.15)
flags[.16,'0.15']=False
assert decide(s,flags)==(.46,.08)
flags[.22,'raw']=False
assert decide(s,flags) is None
items=[dict(targets=[(j%16)^i for i in range(4)]) for j in range(48)]
top=[[r['targets'][s] for r in items] for s in [0,0,1,2,3]]
base=thresholds(items,top)
for j,k in enumerate([0,0,1,2,3]):top[j][k]=-1
v=thresholds(items,top)
assert np.allclose(v,[15/16,1,1,12/16,15/16]) and not valid(v,base)
assert valid(base-.05,base) and not valid(base-.0501,base)
print('PASS')

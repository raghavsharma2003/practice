"""One wrong donor across all four insertions must affect exactly four recipient groups."""
import numpy as np
from carrier_audit import grouping
from transfer_check import evidence
from pathlib import Path
import json
v=[]
for shift in (0,0,1,2,3):
    correct=list(range(48))
    top=correct.copy()
    top[shift]=-1
    v.append(dict(answer=correct,winner=top))
a,b=grouping(v)
assert (a.all((0,1)).sum(),b.all((0,1)).sum())==(12,15)
assert np.array_equal(np.nonzero(~b.all((0,1)))[0],[0])
for row in v:
    row['winner']=row['answer'].copy()
    row['winner'][0]=-1
a,b=grouping(v)
assert (a.all((0,1)).sum(),b.all((0,1)).sum())==(15,12)
d=json.loads(Path('outputs/g.transmit.txt').read_text())
print('recipient',evidence(d))
print('donor',evidence(d,donors=True))

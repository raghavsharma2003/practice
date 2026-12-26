"""Strong change on the speaker plus a fixed first vs second slot offset."""
from moving_stats import tables
from moving import plan
from validate_phase import validation
import numpy as np

s=plan('H')
rows=[validation('H')[d['index']] for d in s['decisions']]
base=np.zeros((6,len(rows),2))
values={}
for first in (False,True):
    values[first,()]=base
    for c in s['cells']:
        w,a,k,seed=c
        v=base.copy()
        v[0,:,0]=(int(bool(w & (1 if first else 2)))+w*0.01)*a*(seed+1)
        values[first,tuple(c)]=v
u,v,w=tables(rows,values)
for x in v:
    if x['effect']=='alone_content' and x['role']=='paired' and x['term']=='gap':
        assert np.isclose(x['mean'],x['amount'])
        assert np.isclose(x['low'],x['amount']) and np.isclose(x['high'],x['amount'])
print('PASS synthetic cue-only with fixed slot effects',len(u),len(v),len(w))

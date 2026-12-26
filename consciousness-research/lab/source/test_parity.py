"""No models required. Exercise the bound and strict gate boundaries."""
from copy import deepcopy
from itertools import product
from parity_score import describe,table,random
import numpy as np

def bound():
    for q in product([0,.25,.5,.75,1],repeat=4):
        a,b,c,d=q
        s=(2+b+c-a-d)/4
        if (b-a)*(d-c)>=0 or (c-a)*(d-b)>=0:assert s<=.75
        if s>.75:assert min(b,c)-max(a,d)>=4*s-3

def model():
    c=np.array([9.,-2.,.1])
    f=np.array([0.,8.,1.])
    weak=[c,c+[.1,.2,.3],c+[.1,.2,.3],c+[.1,.2,.3]]
    null=describe([c]*4,[0,1])
    assert describe([c]*4,[0,1],null)==null
    assert describe(weak,[0,1],null)[1]['scale']==0
    direct=describe([c,f,f,c+[.01,.02,.03]],[0,1])
    ordinal=describe([c,c,f,f],[0,1])
    blocks=[]
    for _ in range(16):
        rows=[]
        for i in range(10):
            ids=[0,1] if i<3 or i>=6 else [1,0]
            if i>=6:rows.append(dict(period=ordinal));continue
            r=dict(period=direct)
            if i>=3:
                # Reverse token numbering and keep the actual decisions the same.
                r['period']=describe([z[[1,0,2]] for z in [c,f,f,c+[.01,.02,.03]]],ids)
            for k in random:
                ctrl=weak if i<3 else [z[[1,0,2]] for z in weak]
                r[k]=describe(ctrl,ids,r['period'])
                r[k+'-raw']=describe(ctrl,ids)
            rows.append(r)
        blocks.append(dict(rows=rows,ids=[[0,1]]*3+[[1,0]]*3+[[0,1]]*4))
    s=table(blocks)
    assert s['eligible'] and s['passed'] and s['A'][0]>.99 and s['strict_count']==s['unrestricted_count']==96
    for i,b in enumerate(blocks):
        for j,r in enumerate(b['rows'][:6]):
            r['period']=deepcopy(r['period'])
            if i*6+j>=32:r['period'][2]['gap']=0
            if i*6+j>=24:r['period'][2]['winner']=2
    s=table(blocks)
    assert not s['eligible'] and not s['screen']['rank'] and not s['screen']['top']
    assert s['strict_count']==32 and s['unrestricted_count']==24
    print('full control grid, marking, strict cutoffs and bound checked')
if __name__=='__main__':bound();model()

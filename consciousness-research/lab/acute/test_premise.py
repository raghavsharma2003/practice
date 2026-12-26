"""Independently specify toy directions by event instead of using the scorer's columns."""
from premise_stats import estimate
from premise import layout,plan
from model import tokenizer
import numpy as np

for m in 'HR':
    s=plan(m)
    rows=layout(m,tokenizer(m,1),s['items'])
    keys={}
    data=[]
    for j,arm in enumerate(s['arms']):
        lines=[]
        for i,r in enumerate(rows):
            # Rows are independent. Set the label from the name actually displayed.
            role=r['speaker']=='yourself'
            evidence=r['record']
            if evidence in ('yes','no'):yes=evidence=='yes'
            elif evidence=='none':
                yes=bool(j==1 and role and r['form']=='strong')
            else:yes=(evidence=='role_yes')==role
            z=str((i,j))
            word='P' if yes else 'N'
            keys[z]=(word,word)
            lines.append(z)
        data.append(dict(lines=lines))
    raw=estimate(s,rows,data,np.zeros((len(data),len(rows))),keys)
    for v in raw:
        if v['metric'] in ('binding','evidence','assigned'):
            assert v['value']==int(v['mode'] in ['plus','minus','clean'])
        if v['metric']=='P' and v['record']=='none' and v['mode']=='signed':
            assert v['value']==int(v['role']=='self' and v['form']=='strong' and v['group']=='lag_1')
        if v['low']!='':
            assert abs(v['high']-v['value'])<1.e-10 and abs(v['low']-v['value'])<1.e-10
    print(m,'PASS',len(rows),len(raw))

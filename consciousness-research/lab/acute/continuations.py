"""Trace winners without using any word list to choose a perturbation or an item."""
from pathlib import Path
from collections import Counter
import gzip,json,sys
import numpy as np

def candidate(folder,m,rule,dose):
    with gzip.open(folder/(m+'.validate.txt.gz'),'rt') as f:
        head=json.loads(next(f))
        rows=[x for x in map(json.loads,f) if x.get('rule')==rule]
    assert len(rows)==7 and rows[0]['arm']=='pulse'
    c=np.array(head['clean'])
    b=np.array(head['base'])
    for row in rows:
        for d in ('None',str(dose)):
            part=row[d]
            gain,h2=[np.mean(np.asarray(part[key]).reshape(-1,2),0) for key in ['gain','h2']]
            after=np.array(part['winner'])
            print(row['arm'],d,'mean KL, median alpha, capture, H2',
                  *(round(x,6) for x in (np.mean(part['kl']),np.median(part['alpha']),*gain,*h2)),
                  'base hits',*((x==b).reshape(-1,2).sum(0) for x in (c,after)))
    return head,c,np.array(rows[0][str(dose)]['winner'])

if __name__=='__main__':
    from model import tokenizer
    m=sys.argv[1]
    t=tokenizer(m,1)
    h,b,a=candidate(Path('outputs/phase'),m,json.loads(sys.argv[2]),float(sys.argv[3]))
    for i in range(4):
        key=(h['rows'][i]['role']=='yourself',h['rows'][i]['opening'])
        moves=Counter((t.decode([x]),t.decode([y])) for x,y in zip(b[i::4],a[i::4]) if x!=y)
        print(key,'changed',sum(moves.values()),moves.most_common(10))

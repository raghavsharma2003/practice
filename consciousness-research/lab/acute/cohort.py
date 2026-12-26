"""Freeze the paired development sample from unperturbed language only."""
from pathlib import Path
import json,random
import numpy as np
from joint_lines import joint,labels
from check_rollout import read

def select(m):
    h,paths=read(Path('outputs/phase'),m,Path('ROLLOUT.json'))
    unique,extra,order,k=joint(h,paths)
    f=Path('review/lines')/m
    def decode(coder):
        y=np.full(order.max()+1,'?')
        y[order]=labels(f/('extra'+coder+'.txt'),len(extra))
        y[:len(unique)]=labels(f/(coder+'.txt'),len(unique))
        return y[k['clean']],y[k['base']]
    (one,base),(two,other)=map(decode,'ab')
    eligible=[i for i in range(0,len(one),2) if one[i] in 'AD' and two[i] in 'AD' and
              base[i]==other[i]==one[i+1]==two[i+1]=='H']
    pools=[[i for i in eligible if (i//2)%2==j] for j in range(2)]
    rng=random.Random(6401)
    # Distinct questions for the quick sweep, balanced repeated openings in the full panel.
    selected=[]
    for pool in pools:rng.shuffle(pool)
    for _ in range(16):
        for pool in pools:
            ix=next(i for i in pool if i//4 not in {v//4 for v in selected})
            selected.append(ix)
    return dict(eligible=eligible,pilot=sorted(selected))

if __name__=='__main__':
    data={m:select(m) for m in 'RH'}
    print([(m,len(v['eligible']),len(v['pilot'])) for m,v in data.items()])
    Path('COHORT.json').write_text(json.dumps(data,indent=2)+'\n')

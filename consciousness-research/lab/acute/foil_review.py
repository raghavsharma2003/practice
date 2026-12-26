"""Make a masked ledger without prompts, model names, intervention identity or target result."""
from pathlib import Path
import random,csv,sys
import numpy as np
from exact_stats import records
from fork_stats import shuffle,core
from shared import ratings
from analyze import write

def packet(dest):
    rng=random.Random(6254001)
    unlock=[]
    which=[('H','p'),('R','q')]
    rng.shuffle(which)
    for i,(m,_) in enumerate(which):
        data=list(records(Path('outputs/exact')/(m+'.exact.txt.gz'),m,Path('EXACT.json')))
        lines=shuffle(data,m)
        labels=dict(zip(lines,zip(*[ratings(lines,Path('review/exact')/m,k) for k in ('','second')]),strict=True))
        keys=list(set(core(x)['group'] for x in data))
        keys.sort()
        keys.remove('clean')
        rng.shuffle(keys)
        arms={'clean':'baseline',**{k:chr(65+i) for i,k in enumerate(keys)}}
        unlock.extend(dict(model=m,dataset=i,group=g,arm=k) for g,k in arms.items())
        output=[]
        tags={}
        for x in data:
            row=core(x)
            if row['scale']!='raw':continue
            twin=next((v for v in data if v['k']==x['k'] and v['scale']=='matched'),x)
            for j,(item,s,t) in enumerate(zip(x['items'],x['lines'],twin['lines'],strict=True)):
                cat=lambda v:''.join(labels[v])
                output.append(dict(dataset=i,arm=arms[row['group']],draw=(row['seed']%100)+1 if row['seed'] else 0,
                       example=j//2,role='x' if j%2==0 else 'y',topic=tags.setdefault(item['block'],len(tags)),
                       opening=int(item['opening']=='I'),raw=cat(s),matched=cat(t),kl=x['kl'][j],
                       alpha=x['alpha'][j],six=int(x['ok']['joint'][j]),forced=int(x['ok']['chain_and_force'][j]),
                       type_task=int(x['ok']['initial_paired'][j])))
        rng.shuffle(output)
        write(output,dest/f'{i}.csv')
    write(unlock,dest.parent/'key.csv')
if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(parents=True,exist_ok=True)
    packet(root)

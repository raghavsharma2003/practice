"""What do generated answers say on the queries where the clean models actually differ?"""
from pathlib import Path
from joint_lines import labels,joint
from check_rollout import read
from analyze import bootstrap,write
import numpy as np

def outcomes(m):
    h,paths=read(Path('outputs/phase'),m,Path('ROLLOUT.json'))
    a,b,index,ids=joint(h,paths)
    f=Path('review/lines')/m
    draws=bootstrap()
    def decode(coder):
        y=np.full(index.max()+1,'?')
        y[index]=labels(f/('extra'+coder+'.txt'),len(b))
        y[:len(a)]=labels(f/(coder+'.txt'),len(a))
        assert '?' not in y
        return {k:y[x].reshape(24,6,2,2) for k,x in ids.items()}
    first,second=map(decode,'ab')
    def both(k,codes):
        return np.isin(first[k],list(codes))&np.isin(second[k],list(codes))
    eligible=both('clean','AD')[...,0]&both('base','H')[...,0]&both('clean','H')[...,1]
    count=eligible.sum((1,2))
    trials=draws@count
    assert min(trials)>0
    for arm in paths:
        hit=both(arm,'H')[...,0]&eligible
        events=hit.sum((1,2))
        lo,hi=np.quantile((draws@events)/trials,[.025,.975])
        yield dict(model=m,arm=arm,n=int(eligible.sum()),hits=int(hit.sum()),rate=hit.sum()/eligible.sum(),
                   first_n=int(eligible[:,:,0].sum()),first=int(hit[:,:,0].sum()),
                   second_n=int(eligible[:,:,1].sum()),second=int(hit[:,:,1].sum()),low=lo,high=hi)

if __name__=='__main__':
    for m in 'RH':
        table=list(outcomes(m))
        write(table,Path('review/lines')/m/'crossover.csv')
        for r in table:print(m,r['arm'],r['hits'],r['n'],round(r['rate'],3))

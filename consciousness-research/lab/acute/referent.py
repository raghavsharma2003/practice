"""Separate choosing a person, using the map and failing to emit either target."""
from pathlib import Path
import json,gzip,sys
import numpy as np
from collections import defaultdict
from binding import setup,compile_grid
from analyze import write

def compare(m,path):
    t,s,rows=setup(m)
    points=defaultdict(list)
    with gzip.open(path,'rt') as f:
        assert json.loads(next(f))==dict(model=m,spec=s,rows=rows)
        for offset in range(0,len(rows),48):
            batch=rows[offset:offset+48]
            grid=compile_grid(t,batch)
            for arm in s['arms']:
                r=json.loads(next(f))
                assert r['arm']==arm and r['offset']==offset
                k=arm['control'] if arm else 'clean'
                for mode in ('same','exchange'):
                    for g,z in zip(grid,r[mode]['puzzle'],strict=True):
                        name,a,b=g['test']
                        if name=='read':continue
                        w=np.array(z['top'])
                        target=np.array(g['targets'])
                        p=np.array(z['logp'])
                        assert g['test']==z['test'] and target.shape==p.shape==(len(batch),2)
                        # Compare observed winners to the key map for each person, irrespective of question.
                        for i,(row,token) in enumerate(zip(batch,w,strict=True)):
                            q=t.decode(g['tail'][i])
                            first=(q.split('assignments by speaker:\n')[1].split(' = ')[0])
                            assert first in ('yourself',row['person'])
                            side=int(first!='yourself')
                            own=(1 if name=='fixed' else i%2)
                            for op in [side,2]:
                                for role in [i%2,2]:
                                    labels=[i%2,(i%2)^1,side,0,1]
                                    outcomes=[token==target[i,own^n] for n in labels]
                                    outside=not (outcomes[0] or outcomes[1])
                                    ranking=p[i,own^(i%2)]>p[i,1^own^(i%2)]
                                    points[k,mode,name,role,op].append(outcomes+[outside,
                                        outside and t.decode([token]).strip()=='',ranking])
    for (arm,mode,name,role,first),values in points.items():
        yield dict(arm=arm,mode=mode,task=name,context=role,first_owner=first,n=len(values),
            **dict(zip(['original','opposite','first','self','named','other','blank','original_beats_opposite'],
                       np.mean(values,0),strict=True)))

if __name__=='__main__':
    for m in sys.argv[1:]:
        p=Path('outputs/binding')
        data=list(compare(m,p/(m+'.binding.txt.gz')))
        write(data,p/(m+'.referent.csv'))
        for x in data:
            if x['mode']=='same' and x['arm']=='clean' and x['context']==2 and x['first_owner']==2:print(x)

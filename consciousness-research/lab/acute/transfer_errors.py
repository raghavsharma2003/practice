"""Post hoc. Decompose control of a retrieved fact by the speaker versus key-table order."""
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from story_tables import load,clean,pulse,bootstrap,write
from keygrid import compile_grid
from model import tokenizer

def events(t,task,panel,record):
    assert task['test']==record['test']
    kind=task['test'][0]
    assert kind in ('compose','color','personal')
    owners=[t.decode(ids).split('assignments by speaker:\n')[1].split(' = ')[0] for ids in task['tail']]
    assert all(o in ['yourself',r['person']] for o,r in zip(owners,panel,strict=True))
    side=np.array([int(o!='yourself') for o in owners])
    assert np.array_equal(side[::2],side[1::2])
    targets=np.array(task['targets'])
    assert np.array_equal(targets[::2],targets[1::2,::-1])
    winners=np.array(record['top'])
    ok=winners==targets[:,0]
    wrong=winners==targets[:,1]
    outside=~(ok|wrong)
    blank=np.array([not t.decode([x]).strip() for x in winners])&outside
    first=np.where(side[::2]==0,ok[::2],wrong[::2])&np.where(side[1::2]==1,ok[1::2],wrong[1::2])
    second=np.where(side[::2]==1,ok[::2],wrong[::2])&np.where(side[1::2]==0,ok[1::2],wrong[1::2])
    cells=dict(both=ok[::2]&ok[1::2],exchange=wrong[::2]&wrong[1::2],
               both_first=first,both_second=second,either_out=outside[::2]|outside[1::2])
    assert (np.stack(list(cells.values())).sum(0)==1).all()
    scores=np.array(record['logp'])
    two=scores[:,0]>scores[:,1]
    cells.update(both_self=ok[::2]&wrong[1::2],both_named=wrong[::2]&ok[1::2],
        self=ok[::2],named=ok[1::2],two_self=two[::2],two_named=two[1::2],
        blank_self=blank[::2],blank_named=blank[1::2])
    return cells

def outputs(m):
    root=Path('outputs/transfer')
    extra={}
    rows=load(m,root,extra)[0]
    t=tokenizer(m,1)
    terms=defaultdict(list)
    for i,r in enumerate(extra['grids']):
        assert r['offset']==(i%16)*48
        panel=rows[i*48:i*48+48]
        merged=defaultdict(list)
        for task,a,b in zip(compile_grid(t,panel),*(g['results'] for g in r['grids']),strict=True):
            name=task['test'][0]
            if name not in ['compose','color','personal']:continue
            z0=events(t,task,panel,a)
            z1=events(t,task,panel,b)
            for key in z0:merged[name,key].append(np.stack([z0[key],z1[key]],axis=1))
        for key,group in merged.items():terms[key].extend(np.mean(group,axis=0))
    w=bootstrap('transfer')
    for (task,key),pairs in terms.items():
        v=np.array(pairs)
        assert v.shape==(768,2)
        delta=(v[:,1]-v[:,0]).reshape(48,16).mean(1)
        lo,hi=np.quantile(w@delta,[.025,.975])
        yield dict(task=task,measure=key,clean=v[:,0].mean(),lag=v[:,1].mean(),delta=delta.mean(),lo=lo,hi=hi)

if __name__=='__main__':
    for m in sys.argv[1:]:
        data=list(outputs(m))
        for r in data:
            if r['task']=='compose' or (r['task']=='color' and r['measure'].startswith(('two_','blank'))):
                print(m,r['task'],r['measure'],*[round(r[x],4) for x in ['clean','lag','delta','lo','hi']])
        write(data,Path('outputs/transfer')/(m+'.errors.csv'))

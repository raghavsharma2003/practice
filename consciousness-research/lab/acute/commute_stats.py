"""Score the same ballots as RECURRENCE without adding judgments."""
from pathlib import Path
import json,sys
import numpy as np
from commute import find
from recurrence_stats import SEEDS,read,tokenizer,recurrent,testing,write,bootstrap,counts,shuffle,masked,ratings
from review.recurrence.order_ref import audit

def analyze(m,root=Path('outputs/recurrence')):
    t=tokenizer(m,1)
    across={}
    records={(s,k):read(m,s,k,t,across) for k in (8,1) for s in SEEDS}
    answers=[v for batch in records.values() for g in batch for e in sorted(recurrent(g.edges)) for v in g.answers[e]]
    displays=shuffle(masked(dict(all=answers)),m)
    votes=dict(zip(displays,zip(*(ratings(displays,Path('review/recurrence')/m,p)
                                    for p in ('','second')),strict=True),strict=True))
    w=counts(bootstrap('transfer'))
    totals=[]
    entries=[]
    for k in (8,1):
        index=[(g.origin['origin'],g.origin['topic']) for g in records[SEEDS[0],k]]
        table=[]
        for seed in SEEDS:
            group=[]
            assert index==[(g.origin['origin'],g.origin['topic']) for g in records[seed,k]]
            for g in records[seed,k]:
                stats,detail=find(g,votes)
                checks=audit(g,votes)
                assert len(checks)>=8 and all(stats[name]==val for name,val in checks.items()),(stats,checks)
                group.append(stats)
                entries.append(dict(origin=g.origin['origin'],seed=seed,memory=k,questions=g.origin['bank'],
                                    metrics=stats,**detail))
            table.append(group)
        for name in table[0][0]:
            y=np.array([[r[name] for r in block] for block in table],dtype=int)
            summary=testing(y,np.array([topic for _,topic in index]),w)
            passed=None
            if k==8 and name in ('forward','net','worst_net'):
                cut=10 if name=='forward' else 5
                passed=bool(100*y.sum()>=cut*y.size and min(y.sum(1))>0 and summary['empty']==0 and summary['adj']>0)
                print(m,k,name,y.sum(),summary,passed)
            totals.append(dict(memory=k,metric=name,count=y.sum(),**summary,passed=passed))
    write(totals,root/(m+'.commute.csv'))
    with (root/(m+'.commute.jsonl')).open('w') as f:
        for r in entries:print(json.dumps(r,allow_nan=False),file=f)
    print('verified',len(entries),'graphs')

if __name__=='__main__':
    for m in sys.argv[1:]:analyze(m)

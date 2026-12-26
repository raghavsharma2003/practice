"""Diagnose verbatim copy misses. Never change the pass/fail score."""
from pathlib import Path
import gzip,json,sys
from collections import Counter
from model import tokenizer
from analyze import write

def errors(folder,m):
    t=tokenizer(m,1)
    counts=Counter()
    with gzip.open(folder/(m+'.rowdose.txt.gz'),'rt') as f:
        rows=json.loads(next(f))['rows']
        for line in f:
            r=json.loads(line)
            if 'chain' not in r:continue
            a=r['arm'] or dict(control='clean',seed=0)
            for j,x in enumerate(r['chain']):
                read,number,add=x['winner']
                for i,k in enumerate(read):
                    probes=rows[r['offset']+(i^j)]['probes']
                    goal=probes['read']['target']
                    if k==goal:continue
                    gold,actual=(t.decode([v]) for v in (goal,k))
                    later=number[i]==probes['number']['target'] and add[i]==probes['add']['target']
                    counts[a['control'],a['seed'],j,gold,actual,later]+=1
    return [dict(group=g,seed=s,swap=j,expected=json.dumps(y),got=json.dumps(x),
                  case_only=(x!=y and x.casefold()==y.casefold()),both_later=ok,n=n)
            for (g,s,j,y,x,ok),n in counts.items()]

if __name__=='__main__':
    for m in sys.argv[1:]:
        p=Path('outputs/channel')
        records=errors(p,m)
        if records:write(records,p/(m+'.spelling.csv'))
        print(m,sum(r['n'] for r in records),'copy misses',sum(r['n'] for r in records if r['case_only']),
            'case differences',sum(r['n'] for r in records if r['both_later']),'subsequent correct')

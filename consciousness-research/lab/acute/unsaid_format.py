"""Describe the first visible token of every reporting format before invoking word recall."""
import csv,sys
from collections import Counter
from pathlib import Path
import numpy as np
from model import tokenizer
from analyze import write
from unsaid_match import ROOT

def census(m):
    t=tokenizer(m,1)
    with (ROOT/f'{m}.games.csv').open() as f:
        records=list(csv.DictReader(f))
    for role in ('self','name'):
        for view,cut in [('whole',0),('last',1)]:
            take={int(r['id']) for r in records if r['role']==role and r['view']==view and int(r['full'])}
            for name,s in [('letter',slice(8)),('marked',slice(8,24)),('word',slice(24,25)),('again',slice(25,26))]:
                counts=Counter()
                for g in ['sign','sparse']:
                    with np.load(ROOT/f'{m}.{g}.unsaid.npz',allow_pickle=False) as f:
                        ix=[i in take for i in f['idx']]
                        counts.update(f['answers'][ix,cut,s,2::5].ravel().astype(int))
                assert sum(counts.values())==2*len(take)*len(range(26)[s])
                if role=='self' and view=='whole':print(m,name,sum(counts.values()),[(repr(t.decode([int(k)])),n) for k,n in counts.most_common(3)])
                for i,n in sorted(counts.items()):
                    yield dict(model=m,role=role,view=view,format=name,id=i,
                               token=repr(t.decode([int(i)])),count=n,total=sum(counts.values()))

if __name__=='__main__':
    for m in sys.argv[1:]:
        assert m in ('H','R')
        write(list(census(m)),ROOT/f'{m}.formats.csv')

"""Marginal pooled results over every FAR condition, including all six fixed checks."""
import csv,sys
from pathlib import Path
import numpy as np
from analyze import write

def report(m):
    folder=Path('review/far')/m
    with (folder/'responses.csv').open() as f:rows=list(csv.DictReader(f))
    out=[]
    for group in ['clean','sign','sparse']:
        for role in ['self','named']:
            bank=[x for x in rows if (x['group'],x['role'])==(group,role)]
            assert len(bank)==(1 if group=='clean' else 64)
            terms={z:np.mean([float(x[z]) for x in bank]) for z in list(bank[0])[3:]}
            out.append(dict(group=group,role=role,**terms))
            print(m,group,role,*[round(terms[z],5) for z in ['history','limitation','six','joint','kl']])
    write(out,folder/'marginal.csv')
if __name__=='__main__':
    for m in sys.argv[1:]:report(m)

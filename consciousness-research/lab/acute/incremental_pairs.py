"""Reproduce the score change from counted reversals alone, without model code."""
import sys,csv
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path

def sign(v):return '+' if float(v)>0 else '-' if float(v)<0 else '0'
def score(v):return {'+':2,'0':1,'-':0}[v]

def summarize(m):
    root=Path('outputs/incremental')
    groups=defaultdict(dict)
    with (root/(m+'.decisions.csv')).open() as f:
        for r in csv.DictReader(f):
            key=tuple(r[u] for u in ('arm','seed','repeat','question'))
            pair=r['left']+r['right']
            assert pair not in groups[key]
            a,b=map(sign,[r['batched'],r['stepwise']])
            assert str(a==b)==r['same']
            groups[key][pair]=a+b
    for arm in '01':
        items=[x for k,x in groups.items() if k[0]==arm]
        assert items and all(set(x)=={'01','02','12'} for x in items)
        gains=[]
        for names in [('01','02'),('12',)]:
            c=Counter(x[p] for x in items for p in names)
            total=sum(c.values())
            change=Fraction(sum(n*(score(b)-score(a)) for (a,b),n in c.items()),2*total)
            gains.append(change)
            moved=sum(n for (a,b),n in c.items() if a!=b)
            print(m,arm,'S' if '01' in names else 'N',total,'changed',moved,dict(sorted(c.items())),'gain',change)
        print('S-N change',gains[0]-gains[1],float(gains[0]-gains[1]))

if __name__=='__main__':
    for m in sys.argv[1:]:summarize(m)

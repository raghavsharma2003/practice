"""Rerun the original pulse analysis on a distinct archive and a locked clock."""
from pathlib import Path
import sys
from physical_stats import digest,capacity,evaluate
from fork_stats import export
from broad_stats import masked
from analyze import write
from late import late

if __name__=='__main__':
    assert sys.argv[1]=='R'
    p=Path('outputs/late')
    r,a,o,d=digest(p/'R.late.txt.gz','R',expected=late())
    write(d,p/'R.dose.csv')
    write(list(capacity(o)),p/'R.ability.csv')
    print('dose failures',[(x['group'],x['seed'],x['split'],round(x['ratio'],3)) for x in d
                  if x['role']=='both' and not x['within']])
    if sys.argv[2]=='export':export(masked(a),'R',Path(sys.argv[3]))
    else:
        folder=Path('review/late/R')
        table=list(evaluate('R',r,a,o,folder))
        write(table,folder/'summary.csv')
        for z in table:
            if z['group']=='lag_1' and z['metric']=='joint':print(z)

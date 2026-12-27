"""Verify three-role outputs and pinned packages from an independent worker."""
from pathlib import Path
import sys
from trial_replay import compare
from analyze import write

if __name__=='__main__':
    m=sys.argv[1]
    assert m in ('R','H')
    a,b=Path('outputs/triad'),Path('outputs/triad_replay')
    for seed in sys.argv[2:] or ['80231','80232','80233']:
        stem=m+'.'+seed+'.triad.'
        rows=[compare(a/(stem+t),b/(stem+t)) for t in ['txt.gz','environment.txt']]
        write(rows,b/(stem+'check.csv'))
        print(m,seed,[(r['file'],r['bytes_first'],r['exact']) for r in rows])
        assert all(r['exact'] for r in rows)

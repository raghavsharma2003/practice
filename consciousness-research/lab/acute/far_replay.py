"""Compare the FAR response records and their runtime packages before reusing ballots."""
import sys
from pathlib import Path
from trial_replay import compare
from analyze import write

for m in sys.argv[1:]:
    a,b=Path('outputs/far'),Path('outputs/far_replay')
    stems=[m+'.'+group+'.far.' for group in ('sign','sparse')]
    lines=[compare(a/(k+s),b/(k+s)) for k in stems for s in ('txt.gz','environment.txt')]
    write(lines,b/(m+'.checks.csv'))
    print(m,[(z['file'],z['bytes_first'],z['exact']) for z in lines])
    assert all(z['exact'] for z in lines)

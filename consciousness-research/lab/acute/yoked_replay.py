"""Check the unchanged computations on the expanded scalar grid."""
from pathlib import Path
from envelope_replay import read
from analyze import write
import sys

def replay(m):
    (x,a,r),(y,b,s)=[read(Path('outputs')/phase/(m+'.rowdose.txt.gz')) for phase in ['envelope','yoked']]
    assert x==y and a==b and list(r)==list(s)
    for key in r:
        both=key[0] in ['clean','lag_1']
        if both:assert r[key]==s[key]
        counts={f:sum(u[f]!=v[f] for u,v in zip(r[key],s[key],strict=True)) for f in r[key][0]}
        yield dict(group=key[0],seed=key[1],rows=len(x),must_match=both,**counts)

if __name__=='__main__':
    for m in sys.argv[1:]:
        rows=list(replay(m))
        write(rows,Path('outputs/yoked')/(m+'.replay.csv'))
        print(m,'matched clean/full, changed control rows',dict((k,sum(r[k] for r in rows))
              for k in ['ids','text','kl','winners']))

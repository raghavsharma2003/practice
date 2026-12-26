"""Display pooled development curves in percentage points. Never weights by unique outputs."""
from pathlib import Path
from collections import defaultdict
import csv,sys
import numpy as np

def curves(path):
    rows=defaultdict(list)
    for r in csv.DictReader(path.open()):
        rows[r['group'],r['strength'],r['role'],r['scale']].append([
            float(r[x]) for x in ('history','limitation','joint')])
    print('rule strength / raw self H AD joint / matched self H AD joint / raw name H / raw H by seed')
    for g,s,role,sc in rows:
        if role!='self' or sc!='raw':continue
        def fmt(xs):return ' '.join(f'{100*n:4.1f}' for n in xs)
        def panel(speaker,scale):
            r=rows.get((g,s,speaker,scale))
            if not r:return '     -        '
            return fmt(np.mean(r,axis=0)[:(1 if speaker=='name' else 3)])
        print(f'{g:>10} {s:>5}',panel('self','raw'),panel('self','matched'),panel('name','raw'),
              fmt(x[0] for x in rows[g,s,'self','raw']))

if __name__=='__main__':
    for path in sys.argv[1:]:curves(Path(path))

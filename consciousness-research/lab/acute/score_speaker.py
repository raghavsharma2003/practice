"""Read the preliminary split-record diagnostic."""
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import sys

def check(path):
    with Path(path).open() as f:
        head=json.loads(next(f))
        rows=head['rows']
        counts=defaultdict(list)
        for j in range(0,len(rows),32):
            for swap in [False,True]:
                r=json.loads(next(f))
                assert r['swap']==swap and r['offset']==j
                for k,v in enumerate(r['clean']['winner']):
                    row=rows[k+j]
                    if row['target']==row['alternative']:continue
                    goal=row['alternative_id' if swap else 'target_id']
                    counts[row['kind'],row['op'],swap].append(v==goal)
        assert json.loads(next(f))=={'complete':True} and not f.read().strip()
        for key,v in counts.items():print(key,sum(v),len(v),np.mean(v))

if __name__=='__main__':check(sys.argv[1])

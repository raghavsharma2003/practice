"""Full development panels with one balanced opening per prompt, without selection."""
import json,random
from pathlib import Path

def build(m):
    rng=random.Random(50817)
    indices=[]
    for i in range(24):
        labels=[0,1]*4
        rng.shuffle(labels)
        indices.extend(32*i+4*j+2*v for j,v in enumerate(labels))
    spec=json.loads(Path('EXACT.json').read_text())[m]
    arms=[a for a in spec['arms'] if a['control'].endswith('_1') or a['control']=='lag_8']
    assert len(arms)==14
    return dict(indices=indices,arms=arms,dose=.15,length=40,width=96,style='table' if m=='H' else 'trace')

if __name__=='__main__':
    Path('BROAD.json').write_text(json.dumps({m:build(m) for m in 'HR'},indent=2)+'\n')

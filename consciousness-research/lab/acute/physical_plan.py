"""Split calibration by question before looking at any perturbation outcome."""
from pathlib import Path
import json

def plan(m):
    source=json.loads(Path('BROAD.json').read_text())[m]
    calibration=[i for i in source['indices'] if (i//4)%8 in (0,4)]
    evaluation=json.loads(Path('COHORT.json').read_text())[m]['eligible']
    assert len(calibration)==48 and len(evaluation) in [66,98]
    arms=[a for a in source['arms'] if a['control']!='reverse_1']
    return dict(calibration=calibration,indices=evaluation,arms=arms,style=source['style'],
                length=40,width=96,steps=8,grid=[.12,.22,.30,.38,.48,.60,.75,.90],refine=3)

if __name__=='__main__':
    Path('PHYSICAL.json').write_text(json.dumps({m:plan(m) for m in 'HR'},indent=2)+'\n')
